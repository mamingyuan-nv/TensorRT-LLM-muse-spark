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
"""The slot ids KVCacheManagerV2 hands out over a fixed workload, as one digest (a probe, not a test).

Two library builds (or one build with and without a switch) that hand out the same slot ids for the same calls print
the same digest. The workload is seeded: request caches with shared prefixes (reuse matches), commits, closes, a GPU
quota small enough for evictions, and borrowed external pages. Every call is followed by a device synchronisation, so
every slot's ready event is complete whenever the allocator looks at it: the digest does not depend on GPU timing,
only on the allocator's rule.

    python3 slot_sequence_probe.py [--steps N] [--seed S]
"""

import argparse
import hashlib
import json
import os
import random

import torch

from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    GPU_LEVEL,
    AttentionLayerConfig,
    BufferConfig,
    CudaStream,
    GpuCacheTierConfig,
    KVCacheManager,
    KVCacheManagerConfig,
)

TPB = 4
PAGE = 4096


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--quota-mib", type=int, default=2)
    a = ap.parse_args()
    torch.empty(1, device="cuda")
    layers = [AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=PAGE)])]
    mgr = KVCacheManager(KVCacheManagerConfig(tokens_per_block=TPB,
                                              cache_tiers=[GpuCacheTierConfig(quota=a.quota_mib << 20)],
                                              layers=layers, enable_stats=True))
    stream = CudaStream(torch.cuda.Stream().cuda_stream)
    lc = int(mgr.get_layer_group_id(0))
    rng = random.Random(a.seed)
    prefixes = [[rng.randrange(1000) for _ in range(TPB * rng.randrange(1, 12))] for _ in range(24)]
    h = hashlib.sha256()
    open_caches, lent = [], []
    counts = {"create": 0, "commit": 0, "refused": 0, "close": 0, "borrow": 0, "release": 0}
    try:
        for _ in range(a.steps):
            op = rng.random()
            if op < 0.45 or not open_caches:
                toks = list(rng.choice(prefixes)) + [rng.randrange(1000) for _ in range(TPB * rng.randrange(0, 6))]
                cache = mgr.create_kv_cache(None, toks)
                ok = cache.resume(stream) and cache.resize(len(toks))
                torch.cuda.synchronize()
                if not ok:
                    counts["refused"] += 1
                    cache.close()
                    torch.cuda.synchronize()
                    continue
                rest = toks[cache.num_committed_tokens:]
                if rest:
                    cache.commit(rest)
                torch.cuda.synchronize()
                idx = [int(x) for x in cache.get_base_page_indices(lc)]
                h.update(json.dumps(["c", idx]).encode())
                counts["create"] += 1
                counts["commit"] += 1
                open_caches.append(cache)
            elif op < 0.85:
                cache = open_caches.pop(rng.randrange(len(open_caches)))
                cache.close()
                torch.cuda.synchronize()
                counts["close"] += 1
            elif op < 0.93:
                tags = mgr.borrow_external_pages(lc, rng.randrange(1, 6), 90, 90, int(stream))
                torch.cuda.synchronize()
                ids = [int(x) for x in mgr.external_page_slot_ids(tags)] if tags else []
                h.update(json.dumps(["b", ids]).encode())
                if tags:
                    lent.append(tags)
                    counts["borrow"] += 1
            elif lent:
                tags = lent.pop(rng.randrange(len(lent)))
                mgr.release_external_pages(tags, int(stream))
                torch.cuda.synchronize()
                counts["release"] += 1
        st = mgr.get_storage_statistics(GPU_LEVEL)[0]
        h.update(json.dumps(["end", int(st.free), int(st.total)]).encode())
    finally:
        for c in open_caches:
            c.close()
        for tags in lent:
            mgr.release_external_pages(tags, int(stream))
        torch.cuda.synchronize()
        mgr.shutdown()
    print(json.dumps({"digest": h.hexdigest()[:16], "counts": counts, "seed": a.seed, "steps": a.steps,
                      "deterministic_slots": os.environ.get("TLLM_KV_CACHE_MANAGER_V2_DETERMINISTIC_SLOTS", "")}))


if __name__ == "__main__":
    main()
