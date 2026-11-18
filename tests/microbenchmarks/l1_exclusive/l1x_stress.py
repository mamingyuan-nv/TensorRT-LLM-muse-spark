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
"""GPU stress test of the Mooncake store L1-exclusive pre-save (TRTLLM_MOONCAKE_STORE_L1_EXCLUSIVE).

One process per GPU, no MPI (`l1x_stress.sbatch` runs one per GPU of a node inside the container)::

    python3 l1x_stress.py --device 0 [--seconds 300] [--quota-gib 6] [--inject stale:64] [--out DIR]

Each process builds a standalone KV Cache Manager v2 with the Muse Spark context layout (46 SWA-2048 + 16 full
attention layers, FP8 K/V of 16 heads x 64, 32 tokens per block: 1 MiB full-attention pages, the production size) and
the private streaming event sink the executor's KV cache manager attaches, and a real `MooncakeStoreConnectorWorker`
with copy-on-save and its L1 pre-saver (this repository's mooncake_store package grafted over the installed one), whose
store is an in-process fake. Then it plays the executor loop with a small pool so that full-attention blocks are
evicted at a high rate:

  hook     every iteration starts with the pre-saver's hook, as PyExecutor's loops do (current stream, execution
           stream), before anything allocates
  forward  a GPU sleep on the execution stream (--forward-ms) and, per running request, one prefill chunk: resize
           (allocation, evictions), a kernel writing every new page with a pattern that is a function of the block's
           content hash (the store key) on the execution stream, and the commit right after it is enqueued (the
           overlap scheduler commits a chunk before its forward finishes); the host runs one iteration ahead
  requests multi-turn conversations, some on a shared system prompt, extended by later turns that reuse what the cache
           still holds; the scheduler's holds and releases go to the pre-saver as the connector's scheduler sends
           them, and caches close a few iterations after their last chunk (the transfer to the generation server)

The fake store checks every object it is handed against the pattern its key names, byte for byte, on the save thread
before keeping its key. `--inject stale:N` gives N resolved blocks another block's page, `--inject scribble:N`
overwrites N cold blocks' pages on the GPU behind the pre-saver's back; the byte guard must drop them.

Checks (PASS|FAIL lines, then OVERALL): no object with wrong bytes; no guard drop without an injection (any drop means
a stale mapping or an unordered writer), and some with one; pre-save volume; loss f within --max-f; the hook's host
time: p90 within --max-hook-p90-ms and every iteration within --max-hook-ms once Python's garbage collections that ran
inside it are taken out (a full collection walks every live object of the process, tens of milliseconds per million;
the workload keeps its tokens in arrays, which hold no objects, so what remains is the pre-saver's own work), with the
collections reported. A JSON summary per process goes to --out.

Python's garbage collector runs as in the executor: PyExecutor's loop sets the young generation's threshold to
`garbage_collection_gen0_threshold` (20000, --gc-gen0). The first full collections take a census (tracked objects by
type and by package, the mirror's and the pre-saver's sizes; outside the hook, after it), and every few
collections of the middle generation record what they promote to the old one by type: what drives the full
collections (an object promoted counts towards the next one) and what each one walks.

Requests end as the executor ends them: the last chunk is committed and the request released (the scheduler's
`request_finished`) before the next iteration's hook drains the chunk's KV events; the cache closes --close-delay
iterations later (the transfer to the generation server).
"""

import argparse
import ctypes
import faulthandler
import gc
import importlib.util
import json
import os
import random
import re
import sys
import tempfile
import threading
import time
import traceback
from array import array
from collections import deque
from pathlib import Path
from types import SimpleNamespace

GIB, MIB = 1 << 30, 1 << 20
PKG = "tensorrt_llm._torch.pyexecutor.connectors.mooncake_store"


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=300.0, help="workload duration")
    ap.add_argument(
        "--quota-gib", type=float, default=6.0, help="KVCM GPU quota (small: high eviction rate)"
    )
    ap.add_argument(
        "--pool-ratio",
        default="0.3,0.7",
        help="initial_pool_ratio per pool group (SWA, full attention): enough sliding-window pages for "
        "--concurrency requests' chunks (window + chunk each), so requests end instead of failing a resize",
    )
    ap.add_argument("--num-layers", type=int, default=62)
    ap.add_argument(
        "--full-every", type=int, default=4, help="every Nth layer from the last is full attention"
    )
    ap.add_argument("--swa-window", type=int, default=2048)
    ap.add_argument("--kv-heads", type=int, default=16)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--tokens-per-block", type=int, default=32)
    ap.add_argument(
        "--chunk-tokens", type=int, default=4096, help="prefill chunk per request per iteration"
    )
    ap.add_argument("--concurrency", type=int, default=3, help="requests prefilling at once")
    ap.add_argument(
        "--max-prompt-chunks",
        type=int,
        default=6,
        help="a new conversation's first turn, in chunks",
    )
    ap.add_argument(
        "--max-turn-chunks", type=int, default=3, help="what a later turn appends, in chunks"
    )
    ap.add_argument("--new-conversation-p", type=float, default=0.35)
    ap.add_argument(
        "--shared-prefix-blocks",
        type=int,
        default=64,
        help="system prompt some conversations share",
    )
    ap.add_argument(
        "--forward-ms", type=float, default=150.0, help="GPU time per iteration (a sleep kernel)"
    )
    ap.add_argument(
        "--close-delay", type=int, default=3, help="iterations a finished request keeps its cache"
    )
    ap.add_argument("--ring-gib", type=float, default=2.0, help="copy-on-save ring")
    ap.add_argument(
        "--presave-gib", type=float, default=0.25, help="window floor (small pool: small window)"
    )
    ap.add_argument("--presave-max-gib", type=float, default=1.0, help="window ceiling")
    ap.add_argument("--lead-s", type=float, default=4.0, help="window: seconds of evictions")
    ap.add_argument("--mib-per-iter", type=float, default=2048.0)
    ap.add_argument("--save-threads", type=int, default=2)
    ap.add_argument(
        "--inject", default="", help="stale:N or scribble:N (the byte guard must drop them)"
    )
    ap.add_argument("--inject-after-s", type=float, default=30.0)
    ap.add_argument(
        "--max-f", type=float, default=0.10, help="loss f allowed (blocks leaving L1 unsaved)"
    )
    ap.add_argument("--max-hook-p90-ms", type=float, default=50.0)
    ap.add_argument(
        "--gc-gen0",
        type=int,
        default=20000,
        help="young-generation GC threshold during the loop (PyExecutor's garbage_collection_gen0_threshold); 0: "
        "Python's default",
    )
    ap.add_argument(
        "--resolver",
        default="cache",
        help="TRTLLM_MOONCAKE_STORE_L1_RESOLVE (cache: the locked resolver the deployment with every feature uses)",
    )
    ap.add_argument("--gc-census", type=int, default=2, help="full collections that take a census")
    ap.add_argument(
        "--gc-promotion-every",
        type=int,
        default=3,
        help="every Nth middle-generation collection records what it promotes (0: never)",
    )
    ap.add_argument(
        "--max-hook-ms",
        type=float,
        default=50.0,
        help="every iteration's hook, net of garbage collections that ran inside it",
    )
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--watchdog-s", type=float, default=1800.0)
    ap.add_argument(
        "--src", default=str(Path(__file__).resolve().parents[3]), help="repository root"
    )
    ap.add_argument("--out", default="")
    return ap.parse_args()


class Checks:
    def __init__(self, tag):
        self.tag = tag
        self.items = []

    def ok(self, cond, name, detail=""):
        status = "PASS" if cond else "FAIL"
        self.items.append((status, name, str(detail)[:800]))
        print(f"{status} {name} {self.tag} {detail}", flush=True)
        return cond


class _DeviceBytes:
    def __init__(self, address, size):
        self.__cuda_array_interface__ = {
            "shape": (size,),
            "typestr": "|u1",
            "data": (address, False),
            "version": 3,
        }


def graft_mooncake_store(src):
    """This repository's mooncake_store package in place of the installed one (imported before anything else is)."""
    if PKG in sys.modules:
        raise RuntimeError(f"{PKG} was imported before the graft")
    import tensorrt_llm._torch.pyexecutor.connectors as connectors

    path = Path(src) / "tensorrt_llm" / "_torch" / "pyexecutor" / "connectors" / "mooncake_store"
    spec = importlib.util.spec_from_file_location(
        PKG, path / "__init__.py", submodule_search_locations=[str(path)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[PKG] = module
    spec.loader.exec_module(module)
    connectors.mooncake_store = module
    return path


def pattern_base(conn, group, region):
    """The first int64 word of a page region of the block whose content hash is `conn` (then +1 per word)."""
    return (int.from_bytes(conn[:6], "little") << 12) | (group << 8) | (region << 4)


class VerifyingStore:
    """The store, checking every object it is handed against the pattern its key names (on the save threads)."""

    KEY = re.compile(r"/lg(\d+)/t\d+b\d+/([0-9a-f]+)$")

    def __init__(self):
        self.region_sizes = {}  # group -> [region sizes]
        self.keys = set()
        self.ok = 0
        self.bad = 0
        self.bad_examples = []
        self.bytes = 0
        self.lock = threading.Lock()
        self._aranges = {}
        #: Per save thread scratch arrays (the check runs in numpy, which drops the GIL for the big loops: a
        #: deployment's save threads hand pages to the store's native client, they do not hold the GIL for each byte).
        self._scratch = threading.local()

    def register_buffer(self, address, size):
        return 0

    def unregister_buffer(self, address):
        return 0

    def batch_is_exist(self, keys):
        with self.lock:
            return [1 if key in self.keys else 0 for key in keys]

    def _check(self, key, addresses, sizes):
        import numpy as np

        match = self.KEY.search(key)
        if match is None:
            return f"unparsable key {key}"
        group, conn = int(match.group(1)), bytes.fromhex(match.group(2))
        regions = self.region_sizes.get(group)
        if regions is None:
            return f"no region sizes for group {group}"
        if sum(int(n) for n in sizes) != sum(regions):
            return f"{sum(int(n) for n in sizes)} bytes, page has {sum(regions)}"
        # The page's bytes as the store reads them (its buffers in order), viewed in place, region by region.
        views = [
            np.frombuffer((ctypes.c_char * int(n)).from_address(int(a)), dtype=np.uint8)
            for a, n in zip(addresses, sizes)
        ]
        data = views[0] if len(views) == 1 else np.concatenate(views)
        scratch = self._scratch
        offset = 0
        for region, size in enumerate(regions):
            words = data[offset : offset + size].view(np.int64)
            arange = self._aranges.get(size)
            if arange is None:
                arange = self._aranges[size] = np.arange(size // 8, dtype=np.int64)
            diff = getattr(scratch, "diff", None)
            if diff is None or diff.size != size // 8:
                diff = scratch.diff = np.empty(size // 8, dtype=np.int64)
            expected = pattern_base(conn, group, region)
            np.subtract(words, arange, out=diff)
            if diff.min() != expected or diff.max() != expected:
                wrong = np.nonzero(diff != expected)[0]
                first = int(wrong[0])
                return (
                    f"group {group} region {region}: {wrong.size} of {size // 8} words wrong, first at {first}: "
                    f"{int(words[first]):#x} != {expected + first:#x}"
                )
            offset += size
        return None

    def batch_put_from_multi_buffers(self, keys, addresses, sizes, *_args, **_kwargs):
        results = []
        for key, page_addresses, page_sizes in zip(keys, addresses, sizes):
            problem = self._check(key, page_addresses, page_sizes)
            with self.lock:
                if problem is None:
                    self.ok += 1
                    self.keys.add(key)
                    self.bytes += sum(page_sizes)
                else:
                    self.bad += 1
                    if len(self.bad_examples) < 20:
                        self.bad_examples.append(f"{key}: {problem}")
            results.append(sum(page_sizes))
        return results

    def batch_get_into_multi_buffers(self, keys, addresses, sizes):
        return [-1] * len(keys)

    def close(self):
        pass


def write_config(directory, ring_gib):
    path = Path(directory) / "mooncake.json"
    path.write_text(
        json.dumps(
            {
                "metadata_server": "http://127.0.0.1:8080/metadata",
                "master_server_address": "127.0.0.1:50051",
                "protocol": "tcp",
                "device_name": "",
                "global_segment_size": "1GiB",
                "local_buffer_size": "256MiB",
                "model_key": "l1x-stress",
                "role": "producer",
            }
        )
    )
    return path


def main():
    a = parse_args()
    faulthandler.enable()
    faulthandler.dump_traceback_later(a.watchdog_s, exit=True)
    checks = Checks(f"gpu={a.device}")
    summary = {"device": a.device, "args": vars(a)}
    try:
        run(a, checks, summary)
    except BaseException as exc:  # noqa: BLE001 - always reach the summary
        checks.ok(
            False, "stress.fatal", f"{type(exc).__name__}: {exc} | {traceback.format_exc()[-2000:]}"
        )
    n_fail = sum(1 for status, _, _ in checks.items if status == "FAIL")
    print("OVERALL PASS" if n_fail == 0 else f"OVERALL FAIL ({n_fail} FAIL)", flush=True)
    summary["checks"] = checks.items
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, f"gpu{a.device}.json"), "w") as f:
            json.dump(summary, f, indent=1, default=str)
    faulthandler.cancel_dump_traceback_later()
    return 1 if n_fail else 0


def run(a, checks, summary):
    import torch

    torch.cuda.set_device(a.device)
    torch.empty(1, device="cuda")
    rng = random.Random(a.seed + a.device)
    tpb = a.tokens_per_block
    workdir = tempfile.mkdtemp(prefix="l1x_stress_")
    os.environ.update(
        {
            "MOONCAKE_CONFIG_PATH": str(write_config(workdir, a.ring_gib)),
            "TRTLLM_MOONCAKE_STORE_L1_EXCLUSIVE": "1",
            "TRTLLM_MOONCAKE_STORE_COPY_ON_SAVE": "1",
            "TRTLLM_MOONCAKE_STORE_COPY_ON_SAVE_GIB": str(a.ring_gib),
            "TRTLLM_MOONCAKE_STORE_SAVE_THREADS": str(a.save_threads),
            "TRTLLM_MOONCAKE_STORE_LEDGER": "0",
            "TRTLLM_MOONCAKE_STORE_L1_PRESAVE_GIB": str(a.presave_gib),
            "TRTLLM_MOONCAKE_STORE_L1_PRESAVE_MAX_GIB": str(a.presave_max_gib),
            "TRTLLM_MOONCAKE_STORE_L1_PRESAVE_LEAD_S": str(a.lead_s),
            "TRTLLM_MOONCAKE_STORE_L1_PRESAVE_MIB_PER_ITER": str(a.mib_per_iter),
            "TRTLLM_MOONCAKE_STORE_L1_RESOLVE": a.resolver,
        }
    )
    source = graft_mooncake_store(a.src)
    from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import build_kv_cache_layout_v2
    from tensorrt_llm.runtime import kv_cache_manager_v2 as kv

    worker_module = sys.modules.get(f"{PKG}.worker") or importlib.import_module(f"{PKG}.worker")
    l1x = importlib.import_module(f"{PKG}.l1_exclusive")
    keys = importlib.import_module(f"{PKG}.keys")
    checks.ok(
        hasattr(l1x, "sample_plan"),
        "stress.env",
        f"device {a.device}, mooncake_store from {source}, torch {torch.__version__}",
    )

    # ---- a standalone KVCM with the context layout and the private sink ----
    bpb = a.kv_heads * a.head_dim * tpb
    layers = []
    for i in range(a.num_layers):
        full = (a.num_layers - 1 - i) % a.full_every == 0
        layers.append(
            kv.AttentionLayerConfig(
                layer_id=i,
                buffers=[
                    kv.BufferConfig(role="key", size=bpb),
                    kv.BufferConfig(role="value", size=bpb),
                ],
                sliding_window_size=None if full else a.swa_window,
            )
        )
    cfg = dict(
        tokens_per_block=tpb,
        cache_tiers=[kv.GpuCacheTierConfig(quota=int(a.quota_gib * GIB))],
        layers=layers,
    )
    if a.pool_ratio:
        cfg["initial_pool_ratio"] = [float(x) for x in a.pool_ratio.split(",")]
    sink = kv.StreamingEventSink(max_entries=1 << 20, mm_token_id_offset=None)
    mgr = kv.KVCacheManager(kv.KVCacheManagerConfig(**cfg), event_manager=sink)
    stub = SimpleNamespace(
        impl=mgr, pp_layers=list(range(a.num_layers)), tokens_per_block=tpb, dtype=None
    )
    layout = build_kv_cache_layout_v2(stub)
    groups = len(layout.groups)

    # ---- the worker, with a verifying store ----
    store = VerifyingStore()
    for group in layout.groups:
        store.region_sizes[group.layer_group_id] = [r.size for r in group.regions]
    worker_module._open_store = lambda _config: (store, "127.0.0.1")
    worker_module.validate_node_budget = lambda _config, **_kwargs: None
    llm_args = SimpleNamespace(
        model="/models/l1x-stress",
        kv_cache_config=SimpleNamespace(tokens_per_block=tpb),
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        context_parallel_size=1,
        sparse_attention_config=None,
        enable_attention_dp=True,
        kv_connector_config=SimpleNamespace(
            connector="mooncake-store", mooncake_store=SimpleNamespace(run_dir=None)
        ),
    )
    worker = worker_module.MooncakeStoreConnectorWorker(llm_args)
    worker.register_kv_cache_layout(layout)
    presaver = worker.l1_presaver
    if not checks.ok(
        presaver is not None, "stress.presaver", f"layout {worker._addressing.describe()}"
    ):
        return
    kvm = SimpleNamespace(impl=mgr, l1_exclusive_event_sink=sink)
    execution = torch.cuda.Stream()
    current = torch.cuda.current_stream()
    words = torch.arange(
        max(r.size for g in layout.groups for r in g.regions) // 8, dtype=torch.int64, device="cuda"
    )

    pools = {}
    for group in layout.groups:
        for index, region in enumerate(group.regions):
            view = torch.as_tensor(
                _DeviceBytes(region.base, region.stride * region.num_slots), device="cuda"
            ).view(torch.int64)
            pools[(group.layer_group_id, index)] = (
                view.view(region.num_slots, region.stride // 8)[:, : region.size // 8],
                region.size // 8,
            )

    def write_pages(group, pages, bases_per_region):
        """One kernel per region: page p of `pages` gets base + word index (on the current torch stream)."""
        index = torch.tensor(pages, dtype=torch.int64, device="cuda")
        for region in range(len(layout.groups[group].regions)):
            view, n = pools[(group, region)]
            base = torch.tensor(bases_per_region[region], dtype=torch.int64, device="cuda")
            view[index] = base[:, None] + words[None, :n]

    # ---- garbage collections (any thread's: each stops every thread) ----
    gc_state = {
        "start": None,
        "ms": 0.0,
        "pauses": [],
        "count": [0, 0, 0],
        "full_ms": 0.0,
        "census_due": 0,
        "census": [],
        "middle": 0,
        "young": None,
        "promoted": {},
        "promoted_by_package": {},
        "promotion_samples": 0,
        "sample_ms": 0.0,
        "sample_now": 0.0,
    }

    def type_name(kind):
        return f"{kind.__module__}.{kind.__qualname__}"

    def package_of(kind):
        module = kind.__module__ or "?"
        if module.startswith(PKG):
            return "mooncake_store (" + module.rsplit(".", 1)[-1] + ")"
        return module.split(".")[0]

    def on_gc(phase, info):
        generation = info.get("generation")
        if phase == "start":
            gc_state["start"] = time.perf_counter()
            gc_state["sample_now"] = 0.0
            if generation == 1 and a.gc_promotion_every > 0:
                gc_state["middle"] += 1
                if gc_state["middle"] % a.gc_promotion_every == 0:
                    # The young objects (by id) a middle-generation collection is about to promote if they live.
                    began = time.perf_counter()
                    gc_state["young"] = {
                        id(o): type(o) for g in (0, 1) for o in gc.get_objects(generation=g)
                    }
                    gc_state["sample_now"] += 1e3 * (time.perf_counter() - began)
            return
        if gc_state["start"] is None:
            return
        if generation == 1 and gc_state["young"] is not None:
            began = time.perf_counter()
            young, gc_state["young"] = gc_state["young"], None
            promoted, by_package = gc_state["promoted"], gc_state["promoted_by_package"]
            for o in gc.get_objects(generation=2):
                kind = young.get(id(o))
                if kind is not None and type(o) is kind:
                    name = type_name(kind)
                    promoted[name] = promoted.get(name, 0) + 1
                    package = package_of(kind)
                    by_package[package] = by_package.get(package, 0) + 1
            gc_state["promotion_samples"] += 1
            gc_state["sample_now"] += 1e3 * (time.perf_counter() - began)
        # The collection itself, without the sampling done in it (counted apart, also taken out of the hook's time).
        gc_state["sample_ms"] += gc_state["sample_now"]
        ms = 1e3 * (time.perf_counter() - gc_state["start"]) - gc_state["sample_now"]
        gc_state["start"] = None
        gc_state["ms"] += ms
        if generation is not None:
            gc_state["count"][generation] += 1
        if generation == 2:
            gc_state["full_ms"] += ms
            if len(gc_state["census"]) + gc_state["census_due"] < a.gc_census:
                gc_state["census_due"] += 1
        if ms >= 5.0:
            gc_state["pauses"].append((round(ms, 1), generation))

    def take_census(when):
        """Tracked objects by type and by package, generation sizes, and the pre-saver's structures."""
        began = time.perf_counter()
        objects = gc.get_objects()
        by_type, by_package = {}, {}
        for o in objects:
            kind = type(o)
            name = type_name(kind)
            by_type[name] = by_type.get(name, 0) + 1
            package = package_of(kind)
            by_package[package] = by_package.get(package, 0) + 1
        mirror = presaver.mirror
        census = {
            "when_s": round(when, 1),
            "tracked": len(objects),
            "generations": [len(gc.get_objects(generation=g)) for g in range(3)],
            "frozen": gc.get_freeze_count(),
            "by_package": sorted(by_package.items(), key=lambda kv: -kv[1])[:15],
            "by_type": sorted(by_type.items(), key=lambda kv: -kv[1])[:30],
            "mirror": {
                name: len(getattr(mirror, name))
                for name in (
                    "nodes",
                    "by_conn",
                    "lru",
                    "cold_saved",
                    "pending",
                    "tips",
                    "released_early",
                    "holds",
                    "requests",
                    "_spare",
                )
                if hasattr(mirror, name)
            },
            "presaver": {
                "paths": len(presaver._paths),
                "sample_batches": len(presaver._sample_batches),
                "capture_wait": len(getattr(presaver, "_capture_wait", ())),
                "save_queue": worker._save_queue.qsize(),
            },
            "harness": {
                "conversations": len(conversations),
                "active": len(active),
                "closing": len(closing),
            },
            "ms": 0.0,
        }
        del objects
        census["ms"] = round(1e3 * (time.perf_counter() - began), 1)
        gc_state["census"].append(census)
        print(f"gc census gpu={a.device}: {json.dumps(census)}", flush=True)

    gc.callbacks.append(on_gc)

    def tokens_of(count):
        """Random token ids in an int32 array (no Python object per token; KVCM takes it as is)."""
        return array("i", (rng.randrange(1, 1 << 30) for _ in range(count)))

    # ---- the workload ----
    shared = tokens_of(a.shared_prefix_blocks * tpb)
    conversations = []
    active = []
    closing = deque()
    hook_ms = []
    hook_gc_ms = []
    stats = {
        "requests": 0,
        "aborted": 0,
        "not_admitted": 0,
        "finished": 0,
        "chunks": 0,
        "turns": 0,
        "closed": 0,
    }
    next_id = [1]
    injected = {"stale": 0, "scribble": 0}
    inject_kind, _, inject_n = a.inject.partition(":")
    inject_n = int(inject_n or 0)

    def new_request():
        if not conversations or rng.random() < a.new_conversation_p:
            head = shared if rng.random() < 0.5 else array("i")
            tokens = head + tokens_of(rng.randint(1, a.max_prompt_chunks) * a.chunk_tokens)
            conversations.append(tokens)
            conv = len(conversations) - 1
        else:
            conv = rng.randrange(len(conversations))
            tokens = conversations[conv] + tokens_of(
                rng.randint(1, a.max_turn_chunks) * a.chunk_tokens
            )
            conversations[conv] = tokens
            stats["turns"] += 1
        tokens = tokens + tokens_of(rng.randrange(1, tpb))  # a partial tail
        rid = next_id[0]
        next_id[0] += 1
        cache = mgr.create_kv_cache(
            kv.ReuseScope(), tokens[:-1], expected_prompt_length=len(tokens)
        )
        if not cache.resume(execution.cuda_stream):
            cache.close()
            stats["not_admitted"] += 1
            return None
        chain = keys.BlockHashChain(tpb)
        chain.extend(tokens)
        position = cache.num_committed_tokens
        stats["requests"] += 1
        return SimpleNamespace(
            rid=rid, tokens=tokens, cache=cache, chain=chain, position=position, committed=position
        )

    def run_chunk(req):
        end = min(len(req.tokens), req.position + a.chunk_tokens)
        if not req.cache.resize(end):
            return False
        first_block, last_block = req.position // tpb, end // tpb
        with torch.cuda.stream(execution):
            for group in range(groups):
                indices = list(req.cache.get_aggregated_page_indices(group, valid_only=False))
                pages, bases = [], [[] for _ in layout.groups[group].regions]
                for block in range(first_block, min(last_block, len(indices))):
                    page = indices[block]
                    if page < 0:
                        continue
                    pages.append(page)
                    conn = req.chain.hashes[block]
                    for region in range(len(bases)):
                        bases[region].append(pattern_base(conn, group, region))
                if pages:
                    write_pages(group, pages, bases)
        # Committed right after its writes are enqueued, as the overlap scheduler does.
        req.cache.commit(req.tokens[req.committed : end])
        req.committed = end
        req.position = end
        presaver.hold(req.rid, req.chain.hashes, end // tpb)
        stats["chunks"] += 1
        return True

    def finish(req, aborted=False):
        pages = [
            list(req.cache.get_aggregated_page_indices(g, valid_only=False)) for g in range(groups)
        ]
        presaver.release(req.rid, None if aborted else pages)
        closing.append((iteration + a.close_delay, req.cache))

    def inject():
        nodes = [n for n in presaver.mirror.lru.values() if n.resolved and n.saved_at is None]
        rng.shuffle(nodes)
        if inject_kind == "stale" and len(nodes) > inject_n:
            donors = nodes[inject_n:]
            for node in nodes[:inject_n]:
                donor = next(d for d in donors if d.slots != node.slots)
                node.slots = donor.slots
                injected["stale"] += 1
        elif inject_kind == "scribble":
            with torch.cuda.stream(execution):
                for node in nodes[:inject_n]:
                    for group, slot in zip(presaver.fa_groups, node.slots):
                        for region in range(len(layout.groups[group].regions)):
                            pools[(group, region)][0][slot].fill_(-1)
                    injected["scribble"] += 1

    started = time.monotonic()
    iteration = 0
    previous = None
    cycles_per_ms = 1.5e6
    default_thresholds = gc.get_threshold()
    if a.gc_gen0 > 0:
        gc.set_threshold(a.gc_gen0)
    stats_of = presaver._stats
    slow_hooks = []  # (net ms, total ms, collections ms, per-phase ms, lookups, save queue)
    while time.monotonic() - started < a.seconds or active:
        iteration += 1
        if previous is not None:
            previous.synchronize()  # the host runs at most one iteration ahead of the GPU
        gc_before = gc_state["ms"] + gc_state["sample_ms"]
        since = stats_of.since
        phases_before = {name: entry[0] for name, entry in stats_of.phase_ms.items()}
        lookups_before = stats_of.matches
        t0 = time.perf_counter()
        worker.l1_presave(kvm, current, execution)
        total = 1e3 * (time.perf_counter() - t0)
        collected = gc_state["ms"] + gc_state["sample_ms"] - gc_before
        hook_ms.append(total)
        hook_gc_ms.append(collected)
        if stats_of.since == since:  # the 30 s line did not reset the phase sums inside this hook
            slow_hooks.append(
                (
                    round(total - collected, 1),
                    round(total, 1),
                    round(collected, 1),
                    {
                        name: round(entry[0] - phases_before.get(name, 0.0), 1)
                        for name, entry in stats_of.phase_ms.items()
                    },
                    stats_of.matches - lookups_before,
                    worker._save_queue.qsize(),
                )
            )
            if len(slow_hooks) > 64:
                slow_hooks.sort(key=lambda h: -h[0])
                del slow_hooks[8:]
        if gc_state["census_due"]:
            gc_state["census_due"] -= 1
            take_census(time.monotonic() - started)
        if (
            inject_kind
            and not any(injected.values())
            and time.monotonic() - started > a.inject_after_s
        ):
            inject()
        with torch.cuda.stream(execution):
            torch.cuda._sleep(int(a.forward_ms * cycles_per_ms))
        while time.monotonic() - started < a.seconds and len(active) < a.concurrency:
            req = new_request()
            if req is None:
                break
            active.append(req)
        still = []
        for req in active:
            if not run_chunk(req):
                stats["aborted"] += 1
                finish(req, aborted=True)
            elif req.position >= len(req.tokens):
                stats["finished"] += 1
                finish(req)
            else:
                still.append(req)
        active = still
        while closing and closing[0][0] <= iteration:
            closing.popleft()[1].close()
            stats["closed"] += 1
        previous = torch.cuda.Event()
        previous.record(execution)
    elapsed = time.monotonic() - started
    gc.set_threshold(*default_thresholds)
    while closing:
        closing.popleft()[1].close()
    for _ in range(3):
        worker.l1_presave(kvm, current, execution)
    torch.cuda.synchronize()
    deadline = time.monotonic() + 120
    while worker._save_queue.qsize() and time.monotonic() < deadline:
        time.sleep(0.1)
    time.sleep(1.0)
    line = presaver.report()
    print(f"report gpu={a.device}: {line}", flush=True)

    counts = dict(presaver.mirror.counts)
    guard = dict(presaver._stats.guard)
    block = presaver.block_bytes
    leaving = counts["lost"] + counts["removed_presaved"]
    f = counts["lost"] / max(1, leaving)
    hook = sorted(hook_ms)
    p90 = hook[int(0.9 * (len(hook) - 1))] if hook else 0.0
    net = [total - collected for total, collected in zip(hook_ms, hook_gc_ms)]
    slowest = sorted(zip(hook_ms, hook_gc_ms), reverse=True)[:5]
    gc.callbacks.remove(on_gc)
    slow_hooks.sort(key=lambda h: -h[0])
    summary.update(
        {
            "elapsed_s": elapsed,
            "iterations": iteration,
            "workload": stats,
            "counts": counts,
            "guard": guard,
            "store": {
                "ok": store.ok,
                "bad": store.bad,
                "bytes": store.bytes,
                "bad_examples": store.bad_examples,
            },
            "eviction_gib_s": counts["removed"] * block / GIB / max(elapsed, 1e-9),
            "presave_gib_s": counts["presaved"] * block / GIB / max(elapsed, 1e-9),
            "f": f,
            "hook_ms": {
                "mean": sum(hook) / max(1, len(hook)),
                "p90": p90,
                "max": hook[-1] if hook else 0.0,
                "max_net_of_gc": max(net) if net else 0.0,
                "slowest_with_gc_ms": [(round(t, 1), round(g, 1)) for t, g in slowest],
                "slowest_net": slow_hooks[:5],
            },
            "gc": {
                "ms": round(gc_state["ms"], 1),
                "pauses_over_5ms": len(gc_state["pauses"]),
                "largest": sorted(gc_state["pauses"], reverse=True)[:5],
                "in_hooks_ms": round(sum(hook_gc_ms), 1),
                "collections": gc_state["count"],
                "full_ms": round(gc_state["full_ms"], 1),
                "thresholds": [a.gc_gen0 or default_thresholds[0], *default_thresholds[1:]],
                "census": gc_state["census"],
                "promotion_samples": gc_state["promotion_samples"],
                "promoted_by_package": sorted(
                    gc_state["promoted_by_package"].items(), key=lambda kv: -kv[1]
                )[:15],
                "promoted_by_type": sorted(gc_state["promoted"].items(), key=lambda kv: -kv[1])[
                    :30
                ],
                "sampling_ms": round(gc_state["sample_ms"], 1),
                "switch_interval_ms": 1e3 * sys.getswitchinterval(),
            },
            "injected": injected,
            "report": line,
        }
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "args"}, default=str), flush=True)

    checks.ok(
        store.bad == 0,
        "stress.bytes",
        f"{store.ok} objects verified, {store.bad} wrong: {store.bad_examples[:3]}",
    )
    checks.ok(
        store.ok > 0 and counts["presaved"] > 0,
        "stress.volume",
        f"{store.bytes / GIB:.2f} GiB verified",
    )
    checks.ok(
        counts["removed"] > 0,
        "stress.evictions",
        f"{counts['removed']} blocks left L1 "
        f"({summary['eviction_gib_s']:.2f} GiB/s), pre-saved {summary['presave_gib_s']:.2f} GiB/s",
    )
    if inject_kind:
        checks.ok(
            guard["dropped"] > 0,
            "stress.guard_catches",
            f"injected {injected}, guard checked {guard['checked']} dropped {guard['dropped']}",
        )
    else:
        checks.ok(
            guard["dropped"] == 0,
            "stress.guard_quiet",
            f"guard checked {guard['checked']} dropped {guard['dropped']} "
            "(any drop: a stale mapping or an unordered writer)",
        )
        checks.ok(
            f <= a.max_f,
            "stress.loss",
            f"f {100 * f:.2f} % (never tried {counts['lost_never_tried']}, unresolved {counts['lost_unresolved']}, "
            f"guard {counts['lost_guard']}) of {leaving} blocks leaving L1",
        )
    checks.ok(
        p90 <= a.max_hook_p90_ms,
        "stress.hook_time",
        f"hook ms mean {summary['hook_ms']['mean']:.2f} "
        f"p90 {p90:.2f} max {summary['hook_ms']['max']:.2f}",
    )
    checks.ok(
        summary["hook_ms"]["max_net_of_gc"] <= a.max_hook_ms,
        "stress.hook_max",
        f"max {summary['hook_ms']['max_net_of_gc']:.2f} ms net of garbage collections; slowest net (net, total, "
        f"collections, per phase, lookups, save queue) {summary['hook_ms']['slowest_net'][:3]}; slowest (ms, of "
        f"which collections) {summary['hook_ms']['slowest_with_gc_ms']}; collections "
        f"{ {k: summary['gc'][k] for k in ('ms', 'collections', 'full_ms', 'largest', 'thresholds')} }",
    )
    for req in active:
        req.cache.close()
    worker.shutdown()
    mgr.shutdown()


if __name__ == "__main__":
    sys.exit(main())
