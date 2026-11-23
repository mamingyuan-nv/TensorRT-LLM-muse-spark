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
"""A page-storage snapshot of newly allocated pages, waited on another stream, waits for the pages' previous users.

The Mooncake store's asynchronous load (TRTLLM_MOONCAKE_STORE_LOAD_WAIT_PAGES) relies on this: it queues
`PageStorageSnapshot.wait_ready` of the request's pages on its own loader stream instead of an event recorded on the
executor's stream, so it must still wait for a previous owner whose last use of a slot is running, and it should no
longer wait for unrelated work on the executor's stream. Three cases, each through the worker's `_PageWaits`:

  1. a late previous user: cache X on stream S0 (held by a gate, a step still running) is closed; request B on the
     executor's stream S1 gets exactly those slots (a 32-slot pool leaves no other); a marker on the loader stream S2,
     queued after B's page waits, must stay pending until the gate opens -- and B's pages as the connector names them
     (aggregated page indices) must all be in the snapshot;
  2. an unrelated busy executor stream: the slots' previous users are done, S1 is held by a gate (a step that does
     not touch these pages); the marker on S2 must complete while S1 is still held (an event recorded on S1, the old
     wait, stays pending);
  3. the allocator hands out ready slots first: of 32 free slots, 16 still carry a held previous user and 16 do not;
     a 16-slot request gets the ready ones, and its marker does not wait for the gate.

Each switch combination runs in a child process (the switches are read once): the default, and the mainline set
(LAZY_SLOT_SCRUB + FAST_PAGES). Before the gates, one merge on two briefly busy streams makes the manager create its
pool of temporary streams (as in test_close_reuse_order.py).
"""

import json
import os
import subprocess
import sys
import time

import pytest

_TEST_DIR = os.path.dirname(os.path.abspath(__file__))
_LAZY = "TLLM_KV_CACHE_MANAGER_V2_LAZY_SLOT_SCRUB"
_FAST = "TLLM_KV_CACHE_MANAGER_V2_FAST_PAGES"
_ORDERED = "TLLM_KV_CACHE_MANAGER_V2_STREAM_ORDERED_EVENTS"
_TPB = 16
_SLOTS = 32
# Bytes per K / V buffer of a block: 32 slots = 4 MiB, a whole multiple of the GPU allocation granularity.
_BUF = 64 * 1024


def _worker() -> dict:
    sys.path.insert(0, _TEST_DIR)
    from cuda_test_utils import CachedCudaStream, init_cuda_once
    from kernels import HostGate, keep_stream_busy

    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.worker import _PageWaits
    from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2 import _introspection
    from tensorrt_llm.runtime import kv_cache_manager_v2 as kv

    init_cuda_once()
    event = _introspection.CachedCudaEvent
    mgr = kv.KVCacheManager(
        kv.KVCacheManagerConfig(
            tokens_per_block=_TPB,
            cache_tiers=[kv.GpuCacheTierConfig(quota=_SLOTS * 2 * _BUF)],
            layers=[
                kv.AttentionLayerConfig(
                    layer_id=0,
                    buffers=[kv.BufferConfig(role="key", size=_BUF), kv.BufferConfig(role="value", size=_BUF)],
                    sliding_window_size=None,
                )
            ],
            enable_partial_reuse=False,
        )
    )
    lg = mgr.get_layer_group_id(0)
    holders = [CachedCudaStream() for _ in range(4)]
    s0, s1, s2, s3 = (int(h.handle) for h in holders)

    def cache_on(stream, num_slots):
        tokens = num_slots * _TPB - 8
        cache = mgr.create_kv_cache(kv.ReuseScope(), None, expected_prompt_length=tokens)
        cache.cuda_stream = stream
        cache.stop_committing()
        assert cache.resume(stream)
        assert cache.resize(tokens + 8, tokens)
        return cache

    def pages_of(cache):
        return sorted(p for p in cache.get_aggregated_page_indices(lg, valid_only=True))

    def marker_after_page_waits(cache, stream):
        """What the loader does: queue the request's page waits on its stream; a marker stands for its first copy."""
        snapshot = cache.get_page_storage_snapshot(lg)
        covered = set(pages_of(cache)).issubset(snapshot.base_page_indices)
        _PageWaits([snapshot]).queue_on(stream)
        return event(stream), covered

    def pending(ev):
        return not ev.query_complete()

    out = {"pool": [s.total for s in mgr.get_storage_statistics()]}
    keep_stream_busy(s0, 200_000_000)
    keep_stream_busy(s1, 200_000_000)
    _introspection.merge_events([event(s0), event(s1)]).synchronize()
    gates = [HostGate(), HostGate(), HostGate()]
    try:
        # 1. a late previous user
        gates[0].block_stream(s0)
        cache_x = cache_on(s0, _SLOTS)
        pages_x = pages_of(cache_x)
        cache_x.close()
        cache_b = cache_on(s1, _SLOTS)
        out["late_same_slots"] = pages_of(cache_b) == pages_x and len(pages_x) == _SLOTS
        marker, out["late_covered"] = marker_after_page_waits(cache_b, s2)
        time.sleep(0.05)
        out["late_blocked_while_held"] = pending(marker)
        gates[0].release()
        marker.synchronize()
        out["late_done_after_release"] = marker.is_closed()
        cache_b.close()
        for h in holders:
            h.synchronize()

        # 2. an unrelated busy executor stream
        gates[1].block_stream(s1)
        old_wait = event(s1)  # what the load waited for before: the executor's stream
        cache_c = cache_on(s1, _SLOTS)
        marker, out["busy_covered"] = marker_after_page_waits(cache_c, s2)
        deadline = time.monotonic() + 2.0
        while pending(marker) and time.monotonic() < deadline:
            time.sleep(0.005)
        out["busy_marker_done_while_executor_held"] = not pending(marker)
        out["busy_old_wait_still_pending"] = pending(old_wait)
        gates[1].release()
        holders[1].synchronize()
        cache_c.close()
        for h in holders:
            h.synchronize()

        # 3. ready slots first: half the pool behind a held previous user, half free and done
        gates[2].block_stream(s0)
        cache_held = cache_on(s0, _SLOTS // 2)
        held_pages = pages_of(cache_held)
        cache_done = cache_on(s3, _SLOTS // 2)
        done_pages = pages_of(cache_done)
        cache_done.close()
        holders[3].synchronize()
        cache_held.close()  # its slots go back while S0 is held
        cache_d = cache_on(s1, _SLOTS // 2)
        out["prefer_got_ready_slots"] = pages_of(cache_d) == done_pages and not set(held_pages) & set(done_pages)
        marker, out["prefer_covered"] = marker_after_page_waits(cache_d, s2)
        deadline = time.monotonic() + 2.0
        while pending(marker) and time.monotonic() < deadline:
            time.sleep(0.005)
        out["prefer_marker_done_while_gate_held"] = not pending(marker)
        gates[2].release()
        cache_d.close()
    finally:
        for gate in gates:
            gate.close()
        for h in holders:
            h.synchronize()
    mgr.shutdown()
    return out


_COMBOS = {
    "default": {},
    "mainline": {_LAZY: "1", _FAST: "1"},
}


@pytest.mark.parametrize("combo", list(_COMBOS), ids=list(_COMBOS))
def test_snapshot_waits_for_previous_users_only(combo):
    env = {k: v for k, v in os.environ.items() if k not in (_LAZY, _FAST, _ORDERED)}
    env.update(_COMBOS[combo])
    proc = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--worker"],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]
    r = json.loads([ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")][-1][7:])
    assert r["pool"] == [_SLOTS] and r["late_same_slots"], r
    # Every page the connector names is in the snapshot whose events the load waits for.
    assert r["late_covered"] and r["busy_covered"] and r["prefer_covered"], r
    # 1. A previous user still running holds the load.
    assert r["late_blocked_while_held"] and r["late_done_after_release"], r
    # 2. Unrelated work on the executor's stream does not (the old stream event would).
    assert r["busy_marker_done_while_executor_held"] and r["busy_old_wait_still_pending"], r
    # 3. Ready slots are handed out first, so a load usually waits for nothing.
    assert r["prefer_got_ready_slots"] and r["prefer_marker_done_while_gate_held"], r


if __name__ == "__main__" and "--worker" in sys.argv:
    print("RESULT " + json.dumps(_worker()), flush=True)
