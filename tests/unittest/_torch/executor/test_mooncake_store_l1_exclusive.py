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
"""Unit tests for L1/L2 exclusivity of full-attention KV (TRTLLM_MOONCAKE_STORE_L1_EXCLUSIVE).

What matters: the mirror keeps KVCM's full-attention eviction order (release deepest first, holds out, reuse touches
the shared prefix); blocks are resolved (pages and a byte reference) at store time, while their committer holds them,
and only resolved blocks are pre-saved; the pre-save copies the coldest blocks' exact bytes under the keys
write-through would have used, orders its copy after the blocks' producing iteration while fencing both executor
streams, and the byte guard drops any block whose copied or post-copy bytes differ from its reference instead of
publishing it; the window follows the eviction rate; per-iteration bytes and lookups are bounded; losses are counted
by reason; the evictor demotes only full-attention blocks of ends a load fully promoted; and with the switch off
nothing changes.

Runs without a GPU, KVCM or Mooncake: CUDA is stubbed explicitly (`torch.cuda.is_available` is patched to False and
the pre-saver's CUDA work is a fake that copies host memory), the store is an in-process fake that keeps the bytes it
is handed, the "device" pages are a host buffer the layout points at, and KVCM's event sink and slot lookup are fakes
driven by the test.
"""

import contextlib
import ctypes
import hashlib
import json
import struct
import threading
import time
from array import array
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import (
    PrefixLoad,
    RequestData,
    SchedulerOutput,
)
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import (
    KvCacheBufferRef,
    KvCacheLayerGroupLayout,
    KvCacheLayout,
    KvCacheRegion,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import eviction, l1_exclusive
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import BlockHashChain, ReuseScope
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.l1_mirror import (
    DEFAULT_SEED,
    L1Mirror,
    wire_hash,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import (
    PageTransfer,
    RequestTransfers,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import (
    MooncakeStoreConnectorScheduler,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.worker import (
    MooncakeStoreConnectorWorker,
    PrefixHit,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX

pytestmark = pytest.mark.cpu_only

TPB = 4
PAGE = 64
SLOTS = 16
ENVS = (
    l1_exclusive.L1_EXCLUSIVE_ENV,
    l1_exclusive.PRESAVE_GIB_ENV,
    l1_exclusive.PRESAVE_MAX_GIB_ENV,
    l1_exclusive.PRESAVE_LEAD_S_ENV,
    l1_exclusive.RING_RESERVE_ENV,
    l1_exclusive.APPLY_BLOCKS_ENV,
    l1_exclusive.APPLY_MS_ENV,
    l1_exclusive.RESOLVE_ENV,
    l1_exclusive.PRESAVE_MIB_PER_ITER_ENV,
    l1_exclusive.PRESAVE_MATCHES_ENV,
    l1_exclusive.RESOLVE_MS_ENV,
    l1_exclusive.TRUST_S_ENV,
    l1_exclusive.DEMOTE_ENV,
    l1_exclusive.RESCUE_ENV,
    l1_exclusive.RESCUE_WAIT_MS_ENV,
    worker_module.COPY_ON_SAVE_ENV,
    worker_module.COPY_ON_SAVE_GIB_ENV,
    "TRTLLM_MOONCAKE_STORE_EVICTOR",
)


# ---- fake KVCM keys and events ----


def kvcm_keys(tokens, salt=b""):
    """Stand-in block keys: chained over the tokens like KVCM's, with a salt changing the root."""
    keys, parent = [], b"root" + salt
    for start in range(0, len(tokens) // TPB * TPB, TPB):
        parent = hashlib.sha256(
            parent + struct.pack(f"<{TPB}q", *tokens[start : start + TPB])
        ).digest()
        keys.append(parent)
    return keys


def wires(tokens, salt=b""):
    return [wire_hash(key) for key in kvcm_keys(tokens, salt)]


def fake_root_wire(tokens):
    """What KVCM's key of a first block is in the default scope (the fake's unsalted root)."""
    return wires(list(tokens))[0]


def stored(tokens, first=0, last=None, salt=b"", lora_id=None):
    """A stored run of blocks [first, last), as the native sink coalesces it."""
    hashes = wires(tokens, salt)
    last = len(hashes) if last is None else last
    return SimpleNamespace(
        block_hashes=hashes[first:last],
        parent_block_hash=hashes[first - 1] if first else None,
        token_ids=list(tokens[first * TPB : last * TPB]),
        lora_id=lora_id,
    )


def removed(tokens, blocks):
    hashes = wires(tokens)
    return SimpleNamespace(block_hashes=[hashes[block] for block in blocks])


def chain(tokens, scope=None):
    hashes = BlockHashChain(TPB, scope=scope)
    hashes.extend(tokens)
    return hashes.hashes


def prompt(start, blocks):
    return list(range(start, start + blocks * TPB))


def make_mirror(clock=None, trust_s=100.0, cap=1000):
    return L1Mirror(
        TPB, PAGE, root_wire=fake_root_wire, cap=cap, trust_s=trust_s, clock=clock or time.monotonic
    )


# ---- the mirror ----


def resolve(mirror, nodes=None, ref=b"r"):
    """Resolve blocks directly (what the pre-saver does with a match and a captured reference)."""
    for slot, node in enumerate(nodes if nodes is not None else list(mirror.nodes.values())):
        if node.conn is not None:
            mirror.set_slots(node, (slot,))
            mirror.set_ref(node, ref)


def test_mirror_tracks_default_scope_chains_under_the_connectors_hashes():
    mirror = make_mirror()
    tokens = prompt(100, 4)
    # Two coalesced runs, the second chained on the first's last block.
    mirror.apply([stored(tokens, 0, 2), stored(tokens, 2, 4)], 1)
    nodes = [mirror.nodes[w] for w in wires(tokens)]
    assert [n.conn for n in nodes] == list(chain(tokens))
    assert [n.depth for n in nodes] == [0, 1, 2, 3]
    assert mirror.tracked == 4 and mirror.untracked == 0
    # All four wait for resolution, newest first; the path to a block is the prompt up to it, as int32.
    assert mirror.next_pending() is nodes[3] and len(mirror.pending) == 4
    path_tokens = array("i")
    path_tokens.frombytes(b"".join(n.tokens for n in mirror.path(nodes[3])))
    assert path_tokens.tolist() == tokens


@pytest.mark.parametrize(
    "event",
    [
        stored(
            prompt(100, 2), salt=b"tenant-a"
        ),  # a salted root: KVCM's key is not the default scope's
        stored(prompt(100, 2), lora_id=3),
        SimpleNamespace(
            block_hashes=wires(prompt(100, 1)),
            parent_block_hash=None,
            token_ids=[b"digest"] * TPB,
            lora_id=None,
        ),
        SimpleNamespace(  # a parent the mirror never saw
            block_hashes=wires(prompt(100, 2))[1:],
            parent_block_hash=wires(prompt(100, 2))[0],
            token_ids=prompt(100, 2)[TPB:],
            lora_id=None,
        ),
    ],
    ids=["salted", "lora", "digest-tokens", "unknown-parent"],
)
def test_mirror_leaves_other_scopes_untracked(event):
    mirror = make_mirror()
    mirror.apply([event], 1)
    assert mirror.tracked == 0 and mirror.untracked == len(event.block_hashes)
    assert not mirror.lru and not mirror.pending and mirror.select(1 << 30, 1 << 30) == []
    mirror.apply([SimpleNamespace(block_hashes=list(event.block_hashes))], 2)
    assert mirror.counts["removed_untracked"] == len(event.block_hashes)
    assert mirror.counts["lost"] == 0 and mirror.removed_total == len(event.block_hashes)


def test_mirror_release_orders_deepest_first_and_reuse_touches_the_shared_prefix():
    mirror = make_mirror()
    a = prompt(100, 4)
    b = a[: 2 * TPB] + prompt(500, 2)
    mirror.hold(1, chain(a), 4)
    mirror.apply([stored(a)], 1)
    # Stored while held: not evictable.
    assert mirror.held == 4 and not mirror.lru
    resolve(mirror)
    mirror.release(1, [[0, 1, 2, 9]])
    # KVCM drops the last block first: it is the least recent, block 0 the most.
    assert [n.depth for n in mirror.lru.values()] == [3, 2, 1, 0]
    # The request ended on another page than the tree's for block 3 (a private copy): counted, nothing more.
    assert mirror.counts["release_mismatch"] == 1 and mirror.nodes[wires(a)[3]].slots == (3,)
    # B reuses blocks 0-1 (they leave the cold order while held) and adds two of its own.
    mirror.hold(2, chain(b), 4)
    assert [n.depth for n in mirror.lru.values()] == [3, 2]
    mirror.apply([stored(b, first=2)], 2)
    mirror.release(2)
    order = [(n.depth, n.conn in chain(a)) for n in mirror.lru.values()]
    assert order == [(3, True), (2, True), (3, False), (2, False), (1, True), (0, True)]


def test_mirror_holds_are_counted_per_request():
    mirror = make_mirror()
    tokens = prompt(100, 2)
    mirror.apply([stored(tokens)], 1)
    mirror.hold(1, chain(tokens), 2)
    mirror.hold(2, chain(tokens), 2)
    mirror.release(1)
    assert not mirror.lru
    mirror.release(2)
    assert len(mirror.lru) == 2
    # Releasing an unknown request, or twice, changes nothing.
    mirror.release(2)
    mirror.release(99)
    assert len(mirror.lru) == 2 and not mirror.holds


def test_mirror_selects_resolved_blocks_of_the_cold_window_within_the_budget():
    mirror = make_mirror()
    tokens = prompt(100, 6)
    mirror.apply([stored(tokens)], 1)
    nodes = [mirror.nodes[w] for w in wires(tokens)]
    # Nothing is pre-savable before it is resolved (pages and reference both).
    assert mirror.select(6 * PAGE, 6 * PAGE) == []
    resolve(mirror, nodes[:5])
    mirror.set_slots(nodes[5], (5,))
    # Cold order: depth 0 (stored first) .. depth 5.
    assert [n.depth for n in mirror.select(3 * PAGE, 2 * PAGE)] == [0, 1]
    picked = mirror.select(3 * PAGE, 10 * PAGE)
    assert [n.depth for n in picked] == [0, 1, 2]
    mirror.mark_saved(picked[:2])
    # Saved blocks stay in the window: one slot of it is left.
    assert [n.depth for n in mirror.select(3 * PAGE, 10 * PAGE)] == [2]
    assert mirror.select(2 * PAGE, 10 * PAGE) == []
    # Block 5 has its page but no reference yet: it takes its place in the window, nothing more.
    assert [n.depth for n in mirror.select(10 * PAGE, 10 * PAGE)] == [2, 3, 4]


def test_mirror_resolution_gives_up_and_contradictions_undo_it():
    mirror = make_mirror()
    tokens = prompt(100, 2)
    mirror.apply([stored(tokens)], 1)
    first, second = (mirror.nodes[w] for w in wires(tokens))
    mirror.resolve_failed(second, "unreachable")
    assert second.wire in mirror.pending
    mirror.resolve_failed(second, "unreachable")
    assert second.wire not in mirror.pending and mirror.counts["resolve_unreachable"] == 2
    assert mirror.set_slots(first, (3,)) and mirror.set_slots(first, (3,))
    assert not mirror.set_slots(first, (4,))
    assert first.slots is None and mirror.counts["resolve_conflict"] == 1


def test_mirror_counts_losses_by_reason_and_resolves_a_reattached_block_again():
    mirror = make_mirror()
    tokens = prompt(100, 5)
    mirror.apply([stored(tokens)], 1)
    nodes = [mirror.nodes[w] for w in wires(tokens)]
    resolve(mirror, nodes[:4])
    mirror.mark_saved(nodes[:1])
    mirror.mark_saved(nodes[1:2])
    mirror.guard_dropped(nodes[1].wire)
    assert nodes[1].saved_at is None and not nodes[1].resolved and nodes[1].wire in mirror.lru
    # A rebase detaches a chain and attaches it again in one call: not a removal, but its pages are resolved afresh.
    mirror.apply([removed(tokens, [3, 2]), stored(tokens, first=2, last=4)], 2)
    assert mirror.counts["removed"] == 0 and mirror.counts["restored"] == 2
    assert mirror.nodes[wires(tokens)[3]] is nodes[3] and not nodes[3].resolved
    assert nodes[3].wire in mirror.pending and mirror.removed_total == 0
    resolve(mirror, nodes[2:3])
    # Leaves first, as the sink reports a subtree.
    mirror.apply([removed(tokens, [4, 3, 2, 1, 0])], 3)
    counts = mirror.counts
    assert counts["removed"] == 5 and mirror.removed_total == 5
    assert counts["removed_presaved"] == 1
    assert counts["lost"] == 4
    assert counts["lost_guard"] == 1  # block 1
    assert counts["lost_unresolved"] == 2  # blocks 3 (re-attached) and 4 (never resolved)
    assert counts["lost_never_tried"] == 1  # block 2
    assert not mirror.nodes and not mirror.lru and not mirror.by_conn and not mirror.pending


def test_mirror_saves_again_once_the_store_copy_is_too_old_to_trust():
    now = [0.0]
    mirror = make_mirror(clock=lambda: now[0], trust_s=10.0)
    tokens = prompt(100, 1)
    mirror.apply([stored(tokens)], 1)
    node = mirror.nodes[wires(tokens)[0]]
    resolve(mirror, [node])
    mirror.mark_saved([node])
    mirror.hold(1, chain(tokens), 1)
    now[0] = 5.0
    mirror.release(1)
    assert mirror.in_store(node) and mirror.select(PAGE, PAGE) == []
    now[0] = 30.0
    mirror.hold(2, chain(tokens), 1)
    mirror.release(2)
    assert node.saved_at is None and mirror.counts["trust_expired"] == 1
    assert mirror.select(PAGE, PAGE) == [node]


def test_mirror_keeps_one_tip_per_stored_run_and_hands_it_up_when_it_leaves():
    mirror = make_mirror()
    a, b = prompt(100, 6), prompt(200, 2)
    # Chunk 1 of `a`, then `b`, then chunk 2 of `a` hanging off chunk 1's end: that end stops being a tip.
    mirror.apply([stored(a, 0, 3), stored(b), stored(a, 3, 6)], 1)
    wa, wb = wires(a), wires(b)
    assert list(mirror.tips) == [wb[-1], wa[-1]]
    # The tip leaves the cache: its parent, still pending, takes over (at the old end).
    mirror.apply([removed(a, [5])], 2)
    assert list(mirror.tips) == [wa[4], wb[-1]]
    # A tip that is no longer pending is dropped lazily by the resolver; a new run on it takes its place again.
    mirror.apply([stored(a, 5, 6)], 3)
    assert list(mirror.tips) == [wb[-1], wa[5]]


def test_mirror_remembers_when_a_request_released_a_block():
    now = [10.0]
    mirror = make_mirror(clock=lambda: now[0])
    tokens = prompt(100, 2)
    mirror.apply([stored(tokens)], 1)
    mirror.hold(1, chain(tokens), 2)
    node = mirror.nodes[wires(tokens)[-1]]
    assert mirror.is_held(node) and not mirror.released_within(node, 2.0)
    now[0] = 11.0
    mirror.release(1)
    assert not mirror.is_held(node) and mirror.released_within(node, 2.0)
    now[0] = 13.5
    assert not mirror.released_within(node, 2.0)


def test_mirror_reuses_nodes_of_blocks_that_left_once_no_block_points_at_them():
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.l1_mirror import (
        RECYCLE_AFTER_ITERS,
    )

    mirror = make_mirror()
    a, b, c = prompt(100, 3), prompt(200, 1), prompt(300, 1)
    mirror.apply([stored(a)], 1)
    first, _, last = (mirror.nodes[w] for w in wires(a))
    mirror.mark_saved([last])
    # The leaf leaves; so does the root while its child stays (it still names the root as its parent).
    mirror.apply([removed(a, [2, 0])], 2)
    assert first.child_count == 1 and last.child_count == 0
    mirror.apply([stored(b)], 1 + RECYCLE_AFTER_ITERS)  # too early: a new node
    assert mirror.nodes[wires(b)[0]] is not last
    mirror.apply([stored(c)], 2 + RECYCLE_AFTER_ITERS)
    reused = mirror.nodes[wires(c)[0]]
    assert reused is last and reused.epoch == 1
    assert reused.saved_at is None and reused.slots is None and reused.depth == 0
    assert reused.conn is not None and reused.wire == wires(c)[0]
    assert all(node is not first for node in mirror.nodes.values())


def test_mirror_is_bounded():
    mirror = make_mirror(cap=3)
    mirror.apply([stored(prompt(100, 5))], 1)
    assert len(mirror.nodes) == 3 and mirror.counts["overflow"] == 2


def test_wire_hash_is_the_sinks_signed_big_endian_prefix():
    assert wire_hash(bytes([0x80] + [0] * 31)) == -(1 << 63)
    assert wire_hash(bytes([0, 0, 0, 0, 0, 0, 1, 2] + [9] * 24)) == 0x0102


def test_sample_plan_covers_start_middle_and_end_of_each_region():
    plan = l1_exclusive.sample_plan([4096, 64, 16])
    assert plan == [(0, 0, 32), (0, 2048, 32), (0, 4064, 32), (1, 0, 32), (1, 32, 32), (2, 0, 16)]


# ---- the worker side ----


class FakeStore:
    """Keeps every value it is handed (copied out of the caller's buffers at put time)."""

    def __init__(self):
        self.objects = {}
        self.put_calls = []
        self.workers = []
        self._lock = threading.Lock()

    def register_buffer(self, address, size):
        return 0

    def batch_is_exist(self, keys):
        with self._lock:
            return [1 if key in self.objects else 0 for key in keys]

    def batch_put_from_multi_buffers(self, keys, addresses, sizes, *_args, **_kwargs):
        with self._lock:
            for key, buffers, lengths in zip(keys, addresses, sizes):
                self.objects[key] = b"".join(
                    ctypes.string_at(int(a), int(n)) for a, n in zip(buffers, lengths)
                )
            self.put_calls.append(list(keys))
        return [sum(lengths) for lengths in sizes]

    def batch_get_into_multi_buffers(self, keys, addresses, sizes):
        return [-1] * len(keys)

    def close(self):
        pass


class DeviceMemory:
    """Host memory standing in for the KV pool: page `slot` of group `g` holds a recognisable pattern."""

    def __init__(self, groups=1):
        self.groups = groups
        self.buffer = (ctypes.c_uint8 * (PAGE * SLOTS * groups))()
        for index in range(len(self.buffer)):
            self.buffer[index] = (index * 7 + index // PAGE) % 251
        self.base = ctypes.addressof(self.buffer)

    def address(self, slot, group=0):
        return self.base + (group * SLOTS + slot) * PAGE

    def page(self, slot, group=0):
        return ctypes.string_at(self.address(slot, group), PAGE)

    def scribble(self, slot, group=0):
        """Another writer takes the page over."""
        ctypes.memset(self.address(slot, group), 0xEE, PAGE)

    def layout(self):
        groups = tuple(
            KvCacheLayerGroupLayout(
                layer_group_id=g,
                layer_ids=(g,),
                window_size=None,
                regions=(
                    KvCacheRegion(
                        base=self.base + g * SLOTS * PAGE,
                        size=PAGE,
                        stride=PAGE,
                        num_slots=SLOTS,
                        buffers=(KvCacheBufferRef(layer_id=g, role="key"),),
                    ),
                ),
            )
            for g in range(self.groups)
        )
        return KvCacheLayout(tokens_per_block=TPB, groups=groups)


class FakeEvent:
    def __init__(self, name):
        self.name = name

    def synchronize(self):
        pass

    def query(self):
        return True


class FakeOps:
    """The pre-saver's CUDA work on host memory: marks are numbered per iteration, copies are memmoves (in order;
    `between(i)` runs after copy i of a pre-save, as a writer racing the copy would)."""

    def __init__(self):
        self.marks = []
        self.copies = []
        self.samples = []
        self.buffers = []
        self.between = None

    def mark(self, streams):
        event = FakeEvent(f"iteration {len(self.marks) + 1}")
        self.marks.append((event, list(streams)))
        return event

    def host_buffer(self, nbytes):
        buffer = (ctypes.c_uint8 * nbytes)()
        self.buffers.append(buffer)
        return ctypes.addressof(buffer), buffer

    def sample(self, dsts, srcs, lens, *, after, fence):
        for dst, src, size in zip(dsts, srcs, lens):
            ctypes.memmove(dst, src, size)
        self.samples.append(SimpleNamespace(srcs=list(srcs), after=after, fence=list(fence)))
        return FakeEvent("samples")

    def copy(self, dsts, srcs, lens, *, after, fence, before_fn=None, after_fn=None):
        for index, (dst, src, size) in enumerate(zip(dsts, srcs, lens)):
            ctypes.memmove(dst, src, size)
            if self.between is not None:
                self.between(index)
        self.copies.append(
            SimpleNamespace(
                srcs=[s for s, n in zip(srcs, lens) if n == PAGE],
                pages=sum(1 for n in lens if n == PAGE),
                after=after,
                fence=list(fence),
            )
        )
        return FakeEvent("copy")

    def take_copy_ms(self):
        return 0.0, 0


class FakeSink:
    def __init__(self):
        self.pending = []
        self.targets = []
        self.stats = SimpleNamespace(dropped_events=0)

    def push(self, *events):
        self.pending.extend(events)

    def set_target_life_cycle(self, life_cycle_id):
        self.targets.append(life_cycle_id)

    def drain_iteration_events(self):
        events, self.pending = self.pending, []
        return events


class FakeMatcher:
    """`reuse_match_pages` over a set of committed chains: (slot, tokens in block) per matched block."""

    def __init__(self):
        self.tree = {}
        self.calls = []

    def add(self, tokens, slots, group=0, tokens_in_block=TPB):
        for depth, slot in enumerate(slots):
            if slot is not None:
                self.tree[(group, tuple(tokens[: (depth + 1) * TPB]))] = (slot, tokens_in_block)

    def __call__(self, tokens, life_cycle_id):
        values = array("i")
        values.frombytes(tokens)
        values = values.tolist()
        self.calls.append((len(values) // TPB, life_cycle_id))
        pages = []
        for depth in range(len(values) // TPB):
            entry = self.tree.get((life_cycle_id, tuple(values[: (depth + 1) * TPB])))
            if entry is None:
                break
            pages.append(entry)
        return len(pages) * TPB, pages


def make_llm_args():
    return SimpleNamespace(
        model="/models/test-model",
        kv_cache_config=SimpleNamespace(tokens_per_block=TPB),
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        context_parallel_size=1,
        sparse_attention_config=None,
        enable_attention_dp=True,
        kv_connector_config=SimpleNamespace(
            connector="mooncake-store", mooncake_store=SimpleNamespace(run_dir=None)
        ),
    )


@pytest.fixture
def store_config(tmp_path, monkeypatch):
    path = tmp_path / "mooncake.json"
    path.write_text(
        json.dumps(
            {
                "metadata_server": "http://127.0.0.1:8080/metadata",
                "master_server_address": "127.0.0.1:50051",
                "protocol": "tcp",
                "device_name": "",
                "global_segment_size": "1GiB",
                "local_buffer_size": "256MiB",
                "model_key": "test-model",
            }
        )
    )
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(path))
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    return path


@pytest.fixture
def fake_store(monkeypatch, store_config):
    store = FakeStore()
    monkeypatch.setattr(worker_module, "_open_store", lambda _config: (store, "10.0.0.1"))
    monkeypatch.setattr(worker_module, "validate_node_budget", lambda _config, **_kwargs: None)
    # CUDA stubbed explicitly: no device, no streams, unpinned ring; the pre-saver's CUDA work is FakeOps.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(l1_exclusive, "native_root_wire", lambda _tpb: fake_root_wire)
    yield store
    for worker in store.workers:
        worker.shutdown()
    worker_module._LOCAL_WORKER = None
    worker_module._LOCAL_WORKER_READY.clear()


@pytest.fixture
def l1_env(monkeypatch):
    """L1-exclusive on with copy-on-save, sized in pages of the fake layout (a fixed window)."""
    monkeypatch.setenv(l1_exclusive.L1_EXCLUSIVE_ENV, "1")
    monkeypatch.setenv(worker_module.COPY_ON_SAVE_ENV, "1")
    # The store self-test (store_health.py, default on) writes its own objects into the fake store at registration;
    # these tests assert the exact set of stored keys.
    monkeypatch.setenv("TRTLLM_MOONCAKE_STORE_SELFTEST", "0")
    set_sizes(monkeypatch, ring_pages=64, window_pages=16, iter_pages=32)


def set_sizes(
    monkeypatch, *, ring_pages, window_pages, iter_pages, max_window_pages=None, reserve=0.5
):
    """Ring, window floor and ceiling (equal unless given) and per-iteration bytes, in pages of the fake layout."""
    gib, mib = float(1 << 30), float(1 << 20)
    monkeypatch.setenv(worker_module.COPY_ON_SAVE_GIB_ENV, repr(ring_pages * PAGE / gib))
    monkeypatch.setenv(l1_exclusive.PRESAVE_GIB_ENV, repr(window_pages * PAGE / gib))
    monkeypatch.setenv(
        l1_exclusive.PRESAVE_MAX_GIB_ENV, repr((max_window_pages or window_pages) * PAGE / gib)
    )
    monkeypatch.setenv(l1_exclusive.PRESAVE_MIB_PER_ITER_ENV, repr(iter_pages * PAGE / mib))
    monkeypatch.setenv(l1_exclusive.RING_RESERVE_ENV, repr(reserve))


@contextlib.contextmanager
def make_worker(fake_store, device):
    worker = MooncakeStoreConnectorWorker(make_llm_args())
    fake_store.workers.append(worker)
    worker.register_kv_cache_layout(device.layout())
    try:
        yield worker
    finally:
        worker.shutdown()


def engage(worker, matcher, ops=None, sink=None):
    """Bind the worker's pre-saver to a fake KV cache manager (its first executor iteration)."""
    presaver = worker.l1_presaver
    assert presaver is not None and worker.l1_presave == presaver.presave
    presaver._matcher_factory = lambda _impl: matcher
    presaver._ops = ops or FakeOps()
    kvm = SimpleNamespace(impl=object(), l1_exclusive_event_sink=sink or FakeSink())
    worker.l1_presave(kvm, "current", "execution")
    assert presaver.engaged
    return presaver, kvm


def iterate(worker, kvm, times=1):
    for _ in range(times):
        worker.l1_presave(kvm, "current", "execution")


def wait_for(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting for the save thread")
        time.sleep(0.01)


def commit(presaver, kvm, worker, sink, matcher, tokens, slots, request_id=7, release=True):
    """A request holds and commits its chain at `slots` (resolved and referenced in the next two iterations), then
    ends."""
    presaver.hold(request_id, chain(tokens), len(slots))
    matcher.add(tokens, slots)
    sink.push(stored(tokens))
    iterate(worker, kvm, 2)
    if release:
        presaver.release(request_id, [list(slots)])


def test_presave_copies_the_coldest_blocks_bytes_under_their_store_keys(fake_store, l1_env):
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink, ops, matcher = FakeSink(), FakeOps(), FakeMatcher()
        presaver, kvm = engage(worker, matcher, ops, sink)
        assert sink.targets == [0]
        tokens = prompt(1000, 4)
        commit(presaver, kvm, worker, sink, matcher, tokens, [3, 5, 7, 9])
        # Resolved at store time (iteration 2), with one lookup for the whole chain, while the request held it ...
        assert matcher.calls == [(4, 0)]
        assert all(n.resolved for n in presaver.mirror.by_conn.values())
        # ... and its reference samples were copied after that iteration's marker, fencing both streams.
        (sample,) = ops.samples
        assert sample.after is ops.marks[1][0] and sample.fence == ["current", "execution"]
        assert ops.copies == []  # held until the request ended: nothing was cold
        iterate(worker, kvm)
        wait_for(lambda: len(fake_store.objects) == 4)
        namespace = worker._namespaces[0]
        for block, slot in enumerate([3, 5, 7, 9]):
            assert fake_store.objects[namespace.key(chain(tokens)[block])] == device.page(slot)
        (copy,) = ops.copies
        # Coldest first; no lookup at pre-save time; ordered after the iteration that saw the blocks stored (the
        # second), not the current one, and both executor streams wait for it.
        assert copy.srcs == [device.address(s) for s in (9, 7, 5, 3)]
        assert matcher.calls == [(4, 0)]
        assert copy.after is ops.marks[1][0]
        assert copy.fence == ["current", "execution"]
        assert all(node.saved_at is not None for node in presaver.mirror.by_conn.values())
        wait_for(lambda: presaver._stats.puts["written"] == 4)
        assert presaver._stats.guard == {"checked": 4, "dropped": 0}
        # The next iteration has nothing left to save in the window.
        iterate(worker, kvm)
        assert len(ops.copies) == 1


def test_byte_guard_drops_a_block_whose_page_changed_before_the_copy(fake_store, l1_env):
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink, ops, matcher = FakeSink(), FakeOps(), FakeMatcher()
        presaver, kvm = engage(worker, matcher, ops, sink)
        tokens = prompt(1000, 3)
        commit(presaver, kvm, worker, sink, matcher, tokens, [3, 5, 7])
        # Another writer took block 1's page over (a stale mapping, or a write the copy is not ordered after).
        device.scribble(5)
        iterate(worker, kvm)
        wait_for(lambda: presaver._stats.puts["items"] == 1)
        namespace, hashes = worker._namespaces[0], chain(tokens)
        assert set(fake_store.objects) == {namespace.key(hashes[0]), namespace.key(hashes[2])}
        assert presaver._stats.guard == {"checked": 3, "dropped": 1}
        # The next iteration takes it back: not in the store, its page no longer trusted, lost if it leaves.
        iterate(worker, kvm)
        node = presaver.mirror.nodes[wires(tokens)[1]]
        assert node.saved_at is None and not node.resolved and node.last_skip == "guard"
        sink.push(removed(tokens, [2, 1, 0]))
        iterate(worker, kvm)
        assert (
            presaver.mirror.counts["lost_guard"] == 1
            and presaver.mirror.counts["removed_presaved"] == 2
        )
        assert "guard 1" in presaver.report()


def test_byte_guard_drops_a_block_whose_page_changed_during_the_copy(fake_store, l1_env):
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink, ops, matcher = FakeSink(), FakeOps(), FakeMatcher()
        presaver, kvm = engage(worker, matcher, ops, sink)
        tokens = prompt(1000, 2)
        commit(presaver, kvm, worker, sink, matcher, tokens, [3, 5])
        # The first page copied (block 1, the coldest) is right in the ring, but its slot is overwritten before the
        # copy ends: the device samples taken after the copy show it.
        ops.between = lambda index: device.scribble(5) if index == 0 else None
        iterate(worker, kvm)
        wait_for(lambda: presaver._stats.puts["items"] == 1)
        assert list(fake_store.objects) == [worker._namespaces[0].key(chain(tokens)[0])]
        assert presaver._stats.guard["dropped"] == 1


def test_resolution_misses_and_conflicts_are_never_presaved(fake_store, l1_env):
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink, ops, matcher = FakeSink(), FakeOps(), FakeMatcher()
        presaver, kvm = engage(worker, matcher, ops, sink)
        tokens = prompt(1000, 4)
        presaver.hold(1, chain(tokens), 4)
        # The tree vouches for blocks 0 and 1 only (block 2 holds a partial page, block 3 is not reached).
        matcher.add(tokens[: 2 * TPB], [3, 5])
        matcher.add(tokens[: 3 * TPB], [None, None, 7], tokens_in_block=TPB - 1)
        sink.push(stored(tokens))
        iterate(worker, kvm, 3)
        counts = presaver.mirror.counts
        # Tried twice (two iterations), then given up.
        assert (counts["resolve_unreachable"], counts["resolve_partial"]) == (2, 2)
        assert len(presaver.mirror.pending) == 0
        # Another chain through block 0 that the tree places elsewhere contradicts it: block 0 is undone.
        other = tokens[:TPB] + prompt(5000, 1)
        matcher.add(other, [4, 11])
        presaver.hold(2, chain(other), 2)
        sink.push(stored(other, first=1))
        iterate(worker, kvm, 2)
        assert counts["resolve_conflict"] == 1
        presaver.release(1)
        presaver.release(2)
        iterate(worker, kvm)
        wait_for(lambda: presaver._stats.puts["items"] == 1)
        hashes = worker._namespaces[0]
        assert set(fake_store.objects) == {
            hashes.key(chain(tokens)[1]),
            hashes.key(chain(other)[1]),
        }
        sink.push(removed(tokens, [3, 2, 1, 0]))
        iterate(worker, kvm)
        assert counts["lost_unresolved"] == 3 and counts["removed_presaved"] == 1


def test_presave_throttles_per_iteration_and_leaves_the_ring_to_window_saves(
    fake_store, l1_env, monkeypatch
):
    device = DeviceMemory()
    ref = 2 * 32  # the guard's samples of a 64 B page
    set_sizes(monkeypatch, ring_pages=16, window_pages=16, iter_pages=2 * (PAGE + ref) // PAGE)
    with make_worker(fake_store, device) as worker:
        sink, ops, matcher = FakeSink(), FakeOps(), FakeMatcher()
        presaver, kvm = engage(worker, matcher, ops, sink)
        assert presaver.ref_len == ref
        tokens = prompt(1000, 4)
        commit(presaver, kvm, worker, sink, matcher, tokens, [3, 5, 7, 9])
        iterate(worker, kvm)
        assert [copy.pages for copy in ops.copies] == [2]
        # Deepest (coldest) first.
        assert ops.copies[0].srcs == [device.address(9), device.address(7)]
        # (Reported after its ring range went back.)
        wait_for(lambda: presaver._stats.puts["items"] == 1)
        # Half the ring stays free for the passes' own saves: with 11 of 16 pages taken, nothing is copied.
        ring = worker._snapshot_ring
        held = ring.take(11 * PAGE)
        iterate(worker, kvm)
        assert len(ops.copies) == 1 and presaver._stats.ring_short == 1
        ring.give_back(held)
        iterate(worker, kvm)
        assert [copy.pages for copy in ops.copies] == [2, 2]
        wait_for(lambda: len(fake_store.objects) == 4)


def test_window_follows_the_eviction_rate(fake_store, l1_env, monkeypatch):
    set_sizes(monkeypatch, ring_pages=64, window_pages=2, iter_pages=32, max_window_pages=12)
    monkeypatch.setenv(l1_exclusive.PRESAVE_LEAD_S_ENV, "2")
    with make_worker(fake_store, DeviceMemory()) as worker:
        sink = FakeSink()
        presaver, kvm = engage(worker, FakeMatcher(), sink=sink)
        now = [100.0]
        presaver._clock = lambda: now[0]
        assert presaver.window_bytes == 2 * PAGE

        def evict(blocks_per_second, seconds):
            for _ in range(seconds):
                now[0] += 1.0
                sink.push(SimpleNamespace(block_hashes=list(range(blocks_per_second))))
                iterate(worker, kvm)

        evict(3, 8)  # 3 blocks/s x 2 s lead = 6 pages
        assert 5 * PAGE <= presaver.window_bytes <= 6 * PAGE
        evict(20, 3)  # 40 pages wanted, 12 at most
        assert presaver.window_bytes == 12 * PAGE
        evict(0, 60)  # the floor again once evictions stop
        assert presaver.window_bytes == 2 * PAGE


def test_resolution_bounds_slot_lookups_per_iteration(fake_store, l1_env, monkeypatch):
    monkeypatch.setenv(l1_exclusive.PRESAVE_MATCHES_ENV, "1")
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink, ops, matcher = FakeSink(), FakeOps(), FakeMatcher()
        presaver, kvm = engage(worker, matcher, ops, sink)
        a, b = prompt(1000, 2), prompt(2000, 2)
        matcher.add(a, [1, 2])
        matcher.add(b, [3, 4])
        sink.push(stored(a), stored(b))
        iterate(worker, kvm)
        # One chain in this iteration (nobody holds either: the oldest stored first), the other in the next.
        assert matcher.calls == [(2, 0)] and len(presaver.mirror.pending) == 4
        iterate(worker, kvm)
        assert len(matcher.calls) == 2
        iterate(worker, kvm)
        assert len(presaver.mirror.pending) == 0
        assert all(node.resolved for node in presaver.mirror.by_conn.values())


def test_every_run_stored_in_an_iteration_is_resolved_in_the_next(fake_store, l1_env, monkeypatch):
    # Job 1973733: only the newest RESOLVE_CANDIDATES pending blocks were looked at, all of one long chunk, so a
    # second or third chunk committed in the same iteration waited until its request had moved on or closed, and its
    # window (and the match) was gone. Resolution now works run end by run end.
    monkeypatch.setattr(l1_exclusive, "RESOLVE_CANDIDATES", 2)
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink, matcher = FakeSink(), FakeMatcher()
        presaver, kvm = engage(worker, matcher, sink=sink)
        prompts = [prompt(1000 * (i + 1), 3) for i in range(3)]
        for i, tokens in enumerate(prompts):
            presaver.hold(i + 1, chain(tokens), 3)
            matcher.add(tokens, [3 * i, 3 * i + 1, 3 * i + 2])
        # Chunked: the first prompt's two chunks come in the same drain, the second hanging off the first.
        sink.push(
            stored(prompts[0], 0, 2),
            stored(prompts[1]),
            stored(prompts[2]),
            stored(prompts[0], 2, 3),
        )
        iterate(worker, kvm)
        # One lookup per prompt (the first prompt's whole path in one), the held ones newest first.
        assert matcher.calls == [(3, 0), (3, 0), (3, 0)]
        iterate(worker, kvm)
        mirror = presaver.mirror
        assert not mirror.pending and not mirror.tips
        assert all(node.resolved for node in mirror.by_conn.values())


def test_released_run_ends_go_first_and_held_ones_newest_first(fake_store, l1_env, monkeypatch):
    monkeypatch.setenv(l1_exclusive.PRESAVE_MATCHES_ENV, "1")
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink, matcher = FakeSink(), FakeMatcher()
        presaver, kvm = engage(worker, matcher, sink=sink)
        # Sizes tell the lookups apart: 1, 2, 3 and 4 blocks.
        old_held, released_late, released_early, new_held = (
            prompt(1000 * (i + 1), i + 1) for i in range(4)
        )
        first = 0
        for rid, tokens in enumerate((old_held, released_late, released_early, new_held), start=1):
            presaver.hold(rid, chain(tokens), len(tokens) // TPB)
            matcher.add(tokens, list(range(first, first + len(tokens) // TPB)))
            first += len(tokens) // TPB
        sink.push(stored(old_held), stored(released_late), stored(released_early), stored(new_held))
        presaver.release(3)
        presaver.release(2)
        for _ in range(4):
            iterate(worker, kvm)
        # One lookup in the first iteration, then the budget doubles while run ends wait.
        assert [blocks for blocks, _ in matcher.calls] == [3, 2, 4, 1]
        assert not presaver.mirror.tips


def test_resolution_time_budget_still_makes_progress(fake_store, l1_env, monkeypatch):
    monkeypatch.setenv(l1_exclusive.RESOLVE_MS_ENV, "0")
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink, matcher = FakeSink(), FakeMatcher()
        presaver, kvm = engage(worker, matcher, sink=sink)
        prompts = [prompt(1000 * (i + 1), 2) for i in range(3)]
        for i, tokens in enumerate(prompts):
            matcher.add(tokens, [2 * i, 2 * i + 1])
        sink.push(*(stored(tokens) for tokens in prompts))
        iterate(worker, kvm)
        assert len(matcher.calls) == 1  # no time left after the first lookup, which always runs
        iterate(worker, kvm, 2)
        assert len(matcher.calls) == 3
        assert presaver._stats.tips_left == 2 and presaver._stats.tips_left_iters == 2


def test_locked_resolution_takes_a_run_its_request_just_released(fake_store, l1_env, monkeypatch):
    # The last chunk of a prompt: committed and released (the request finished) before the next iteration's hook.
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink, matcher = FakeSink(), HoldingMatcher()
        presaver, kvm = engage(worker, matcher, sink=sink)
        recent, stale = prompt(1000, 2), prompt(2000, 2)
        matcher.add(recent, [1, 2])
        matcher.add(stale, [3, 4])
        presaver.hold(1, chain(recent), 2)
        presaver.hold(2, chain(stale), 2)
        sink.push(stored(recent), stored(stale))
        # Released before the drain that shows the blocks stored: the mirror remembers when.
        presaver.release(1)
        presaver.release(2)
        mirror = presaver.mirror
        for conn in chain(stale):
            mirror.released_early[conn] -= l1_exclusive.RELEASE_GRACE_S + 1.0
        iterate(worker, kvm, 2)
        assert all(mirror.nodes[w].resolved for w in wires(recent))
        assert not any(mirror.nodes[w].resolved for w in wires(stale))
        assert mirror.counts["resolve_unheld"] == 2 and not mirror.pending


def test_a_retried_run_end_resolves_the_blocks_above_it_too(fake_store, l1_env, monkeypatch):
    # The first lookup finds none of the chunk (its tip stays pending for a retry); the retry matches the path cached
    # by the first and must still resolve every pending block of the chunk, not the tip alone (with newer chunks
    # stored meanwhile, no other lookup would reach them).
    monkeypatch.setattr(l1_exclusive, "RESOLVE_CANDIDATES", 0)
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink, matcher = FakeSink(), FakeMatcher()
        presaver, kvm = engage(worker, matcher, sink=sink)
        tokens = prompt(1000, 3)
        presaver.hold(1, chain(tokens), 3)
        sink.push(stored(tokens))
        iterate(worker, kvm)
        mirror = presaver.mirror
        assert mirror.counts["resolve_unreachable"] == 3 and len(mirror.pending) == 3
        matcher.add(tokens, [4, 5, 6])
        iterate(worker, kvm, 2)
        assert len(matcher.calls) == 2
        assert all(mirror.nodes[w].resolved for w in wires(tokens)) and not mirror.pending


def test_references_without_room_wait_for_a_later_iteration_with_their_pages(
    fake_store, l1_env, monkeypatch
):
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink, matcher = FakeSink(), FakeMatcher()
        presaver, kvm = engage(worker, matcher, sink=sink)
        # Room for two references at a time; the batch of one iteration is never harvested before the next.
        presaver._samples = l1_exclusive._SampleBuffer(presaver._samples.base, 2 * presaver.ref_len)
        tokens = prompt(1000, 5)
        presaver.hold(1, chain(tokens), 5)
        matcher.add(tokens, [1, 2, 3, 4, 5])
        sink.push(stored(tokens))
        iterate(worker, kvm)
        assert len(matcher.calls) == 1 and presaver._stats.refs_short == 1
        assert len(presaver._capture_wait) == 3
        iterate(worker, kvm, 4)
        mirror = presaver.mirror
        # One lookup in all: the waiting blocks kept their pages.
        assert len(matcher.calls) == 1
        assert all(mirror.nodes[w].resolved for w in wires(tokens)) and not mirror.pending
        assert [mirror.nodes[w].slots for w in wires(tokens)] == [(1,), (2,), (3,), (4,), (5,)]


def test_a_lookup_that_raises_keeps_what_the_pass_resolved_before_it(fake_store, l1_env):
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink = FakeSink()

        class Raising(FakeMatcher):
            def __call__(self, tokens, life_cycle_id):
                if len(self.calls) == 1:
                    self.calls.append(("raised", life_cycle_id))
                    raise RuntimeError("lookup failed")
                return super().__call__(tokens, life_cycle_id)

        matcher = Raising()
        presaver, kvm = engage(worker, matcher, sink=sink)
        a, b = prompt(1000, 2), prompt(2000, 2)
        presaver.hold(1, chain(a), 2)
        presaver.hold(2, chain(b), 2)
        matcher.add(a, [1, 2])
        matcher.add(b, [3, 4])
        sink.push(stored(a), stored(b))
        iterate(worker, kvm)  # b (newest held) resolves, a's lookup raises
        assert presaver._errors == 1
        iterate(worker, kvm, 2)
        mirror = presaver.mirror
        assert all(node.resolved for node in mirror.by_conn.values()) and not mirror.pending


def test_a_short_put_sends_its_blocks_back_to_be_presaved_again(fake_store, l1_env):
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink, ops, matcher = FakeSink(), FakeOps(), FakeMatcher()
        presaver, kvm = engage(worker, matcher, ops, sink)
        fail = {"left": 1}
        put = fake_store.batch_put_from_multi_buffers

        def flaky(keys, addresses, sizes, *args, **kwargs):
            if fail["left"]:
                fail["left"] -= 1
                return [-1] * len(keys)
            return put(keys, addresses, sizes, *args, **kwargs)

        fake_store.batch_put_from_multi_buffers = flaky
        tokens = prompt(1000, 2)
        commit(presaver, kvm, worker, sink, matcher, tokens, [3, 5])
        iterate(worker, kvm)  # pre-saved; the put fails
        wait_for(lambda: presaver._stats.puts["failed"] == 2)
        mirror = presaver.mirror
        iterate(worker, kvm)  # the failure comes back: unsaved, cold again, and pre-saved once more
        assert mirror.counts["put_failed"] == 2
        wait_for(lambda: len(fake_store.objects) == 2)
        assert len(ops.copies) == 2
        assert all(node.saved_at is not None for node in mirror.by_conn.values())


def test_presave_waits_for_the_oldest_retained_iteration_of_old_blocks(fake_store, l1_env):
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink, ops, matcher = FakeSink(), FakeOps(), FakeMatcher()
        presaver, kvm = engage(worker, matcher, ops, sink)
        tokens = prompt(1000, 1)
        commit(presaver, kvm, worker, sink, matcher, tokens, [4], request_id=1, release=False)
        iterate(worker, kvm, l1_exclusive.READY_EVENTS + 3)
        presaver.release(1, [[4]])
        iterate(worker, kvm)
        (copy,) = ops.copies
        assert copy.after is ops.marks[-l1_exclusive.READY_EVENTS][0]


def test_bounded_apply_takes_a_burst_in_over_iterations_and_presaves_meanwhile(
    fake_store, l1_env, monkeypatch
):
    monkeypatch.setenv(l1_exclusive.APPLY_BLOCKS_ENV, "2")
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink, ops, matcher = FakeSink(), FakeOps(), FakeMatcher()
        presaver, kvm = engage(worker, matcher, ops, sink)
        old = prompt(1000, 1)
        commit(presaver, kvm, worker, sink, matcher, old, [1], request_id=1)
        tokens = prompt(2000, 6)
        matcher.add(tokens, [2, 3, 4, 5, 6, 7])
        sink.push(stored(tokens))
        presaver.hold(2, chain(tokens), 6)  # comes while the burst waits: applied after it
        iterate(worker, kvm)
        # Two blocks of the run taken in (split at a block boundary), the rest waits; the cold block the mirror knows
        # is pre-saved meanwhile (removals of known blocks never wait behind stored runs).
        assert len(presaver.mirror.nodes) == 1 + 2 and presaver._stats.behind == 1
        assert len(ops.copies) == 1 and ops.copies[0].srcs == [device.address(1)]
        iterate(worker, kvm, 2)
        assert len(presaver.mirror.nodes) == 1 + 6 and not presaver._backlog
        # The hold was applied after the burst, in order: the burst's blocks are held, the old block is cold.
        assert presaver.mirror.held == 6
        new = [presaver.mirror.nodes[w] for w in wires(tokens)]
        assert [n.conn for n in new] == list(chain(tokens)) and [n.depth for n in new] == list(
            range(6)
        )
        iterate(worker, kvm)
        assert len(ops.copies) == 1


class NoLookups(FakeMatcher):
    """A resolver that must not be needed: every block got its page from a hold's page table."""

    def __call__(self, tokens, life_cycle_id):
        raise AssertionError("resolved by a lookup although the hold carried the page table")


def commit_with_pages(
    presaver, kvm, worker, sink, tokens, slots, request_id=7, release=True, **marks
):
    """A request holds its chain with its page table (as the scheduler does), commits it, and ends."""
    presaver.hold(request_id, chain(tokens), len(slots), pages={0: list(slots)}, **marks)
    sink.push(stored(tokens))
    iterate(worker, kvm, 2)
    if release:
        presaver.release(request_id, [list(slots)])


def test_mirror_takes_pages_and_store_copies_from_holds():
    mirror = make_mirror()
    a, b = prompt(100, 4), prompt(500, 2)
    # Held before its stored event (the pass that computes it): kept until the event comes.
    mirror.hold(1, chain(a), 4, pages=[[3, 5, 7, 9]], stored=(0, 2), promoted=(0, 1))
    assert len(mirror.expected) == 4
    mirror.apply([stored(a)], 1)
    nodes = [mirror.nodes[w] for w in wires(a)]
    assert [n.slots for n in nodes] == [(3,), (5,), (7,), (9,)] and not mirror.expected
    assert [n for n, _ in mirror.resolved_now] == nodes
    assert mirror.counts["resolved_from_pages"] == 4
    # Block 0 was promoted by a load, block 1 is in the store, blocks 2-3 only here.
    assert [n.store_copy for n in nodes] == [2, 1, 0, 0]
    assert mirror.in_store(nodes[1]) and not mirror.in_store(nodes[0])
    # Held after its stored event (a local prefix the request reuses): resolved on the spot.
    mirror.apply([stored(b)], 2)
    mirror.hold(2, chain(b), 2, pages=[[11, BAD_PAGE_INDEX]])
    first, second = (mirror.nodes[w] for w in wires(b))
    assert first.slots == (11,) and second.slots is None
    # Two holds, two pages for one block not stored yet: the lookup decides.
    c = prompt(900, 1)
    mirror.hold(3, chain(c), 1, pages=[[12]])
    mirror.hold(4, chain(c), 1, pages=[[13]])
    mirror.apply([stored(c)], 3)
    assert mirror.nodes[wires(c)[0]].slots is None and mirror.counts["page_mismatch"] == 1
    # A later hold with another page leaves a resolved block's page alone.
    mirror.hold(5, chain(a), 1, pages=[[15]])
    assert nodes[0].slots == (3,) and mirror.counts["page_mismatch"] == 2
    for node in nodes:
        mirror.set_ref(node, b"r")
    mirror.release(1)
    mirror.release(5)
    # Neither store copy is pre-saved while a rescue stands by; the blocks only this rank holds are.
    mirror.rescue = lambda leaving: []
    assert mirror.select(4 * PAGE, 4 * PAGE) == [nodes[3], nodes[2]]
    # Without a rescue a promoted block is pre-saved like any other (its store copy may go first).
    mirror.rescue = None
    assert mirror.select(4 * PAGE, 4 * PAGE) == [nodes[3], nodes[2], nodes[0]]
    mirror.apply([removed(a, [3, 2, 1, 0])], 4)
    counts = mirror.counts
    assert counts["removed_in_store"] == 1 and counts["removed_promoted"] == 1
    assert counts["lost"] == 2 and counts["lost_never_tried"] == 2


def test_mirror_offers_leaving_blocks_to_the_rescue_unique_ones_first():
    mirror = make_mirror()
    tokens = prompt(100, 5)
    mirror.hold(1, chain(tokens), 5, pages=[[1, 2, 3, 4, 5]], stored=(4, 5), promoted=(0, 1))
    mirror.apply([stored(tokens)], 1)
    nodes = [mirror.nodes[w] for w in wires(tokens)]
    for node in nodes[:4]:
        mirror.set_ref(node, b"r")
    mirror.release(1)
    offered = []

    def rescue(candidates):
        offered.append([n.depth for n in candidates])
        return [n.wire for n in candidates[:2]]

    mirror.rescue = rescue
    mirror.apply([removed(tokens, [4, 3, 2, 1, 0])], 2)
    # Block 4 is in the store: not offered. The other four are, leaves first, the promoted block 0 last; the rescue
    # took the first two.
    assert offered == [[3, 2, 1, 0]]
    counts = mirror.counts
    assert counts["removed_rescued"] == 2 and counts["removed_in_store"] == 1
    assert counts["lost_rescue_short"] == 1 and counts["removed_promoted"] == 1
    assert counts["lost"] == 1


def test_page_table_resolution_needs_no_lookup(fake_store, l1_env):
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink, ops = FakeSink(), FakeOps()
        presaver, kvm = engage(worker, NoLookups(), ops, sink)
        tokens = prompt(1000, 4)
        commit_with_pages(presaver, kvm, worker, sink, tokens, [3, 5, 7, 9])
        assert all(n.resolved for n in presaver.mirror.by_conn.values())
        iterate(worker, kvm)
        wait_for(lambda: len(fake_store.objects) == 4)
        namespace = worker._namespaces[0]
        for block, slot in enumerate([3, 5, 7, 9]):
            assert fake_store.objects[namespace.key(chain(tokens)[block])] == device.page(slot)


def rescue_env(monkeypatch, ring_pages=64, wait_ms=0.0):
    """No pre-save window (nothing is saved ahead), so every block that leaves is the rescue's."""
    set_sizes(monkeypatch, ring_pages=ring_pages, window_pages=0, iter_pages=32)
    monkeypatch.setenv(l1_exclusive.PRESAVE_LEAD_S_ENV, "0")
    monkeypatch.setenv(l1_exclusive.RESCUE_WAIT_MS_ENV, repr(wait_ms))


def test_rescue_copies_evicted_blocks_before_anything_reuses_their_pages(
    fake_store, l1_env, monkeypatch
):
    rescue_env(monkeypatch)
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink, ops = FakeSink(), FakeOps()
        presaver, kvm = engage(worker, NoLookups(), ops, sink)
        tokens = prompt(1000, 4)
        commit_with_pages(presaver, kvm, worker, sink, tokens, [3, 5, 7, 9])
        iterate(worker, kvm)
        assert ops.copies == []  # no window: nothing saved ahead
        expected = {s: device.page(s) for s in (3, 5, 7, 9)}
        # The iteration's allocations evict the chain; the drain right after them (start_load_kv) copies it before
        # the forward, the loads and anything on either stream can write those pages ...
        sink.push(removed(tokens, [3, 2, 1, 0]))
        worker.start_load_kv("load stream")
        (copy,) = ops.copies
        assert copy.srcs == [device.address(s) for s in (9, 7, 5, 3)]
        assert copy.fence == ["current", "execution", "load stream"]
        # ... so the pages' next owner may write them now.
        for slot in (3, 5, 7, 9):
            device.scribble(slot)
        wait_for(lambda: len(fake_store.objects) == 4)
        namespace = worker._namespaces[0]
        for block, slot in enumerate([3, 5, 7, 9]):
            assert fake_store.objects[namespace.key(chain(tokens)[block])] == expected[slot]
        counts = presaver.mirror.counts
        assert counts["removed_rescued"] == 4 and counts["lost"] == 0
        wait_for(lambda: presaver._stats.guard["checked"] == 4)
        assert presaver._stats.guard["dropped"] == 0
        assert "rescued 4" in presaver.report()


def test_rescue_takes_what_fits_and_waits_for_the_ring_only_within_its_budget(
    fake_store, l1_env, monkeypatch
):
    rescue_env(monkeypatch, ring_pages=16)
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink, ops = FakeSink(), FakeOps()
        presaver, kvm = engage(worker, NoLookups(), ops, sink)
        per_block = PAGE + presaver.ref_len
        tokens = prompt(1000, 6)
        commit_with_pages(presaver, kvm, worker, sink, tokens, [1, 2, 3, 4, 5, 6])
        iterate(worker, kvm)
        ring = worker._snapshot_ring
        # The passes' own saves hold all of the ring but room for two blocks; no time to wait.
        busy = ring.take(ring.capacity - 2 * per_block)
        sink.push(removed(tokens, [5, 4, 3, 2, 1, 0]))
        worker.start_load_kv("load stream")
        assert sum(copy.pages for copy in ops.copies) == 2
        counts = presaver.mirror.counts
        assert counts["removed_rescued"] == 2 and counts["lost_rescue_short"] == 4
        assert presaver._stats.rescue_short == 4
        ring.give_back(busy)
        wait_for(lambda: presaver._stats.puts["items"] == 1)


def test_rescue_waits_for_the_save_threads_to_free_the_ring(fake_store, l1_env, monkeypatch):
    rescue_env(monkeypatch, ring_pages=8, wait_ms=5000.0)
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink, ops = FakeSink(), FakeOps()
        presaver, kvm = engage(worker, NoLookups(), ops, sink)
        tokens = prompt(1000, 12)
        slots = list(range(1, 13))
        commit_with_pages(presaver, kvm, worker, sink, tokens, slots)
        iterate(worker, kvm)
        # Twelve blocks, a ring with room for four at a time: batches of two, each waiting for earlier puts.
        sink.push(removed(tokens, list(range(11, -1, -1))))
        worker.start_load_kv("load stream")
        assert sum(copy.pages for copy in ops.copies) == 12 and len(ops.copies) >= 3
        assert presaver.mirror.counts["removed_rescued"] == 12
        wait_for(lambda: len(fake_store.objects) == 12)


def test_a_removal_cut_by_the_bounded_apply_is_rescued_in_the_part_that_removes_it(
    fake_store, l1_env, monkeypatch
):
    """Replay 1979051: a drain of more removals than the per-iteration bound was applied in parts, and the blocks of
    a part that was not the drain's last were rescued only at the next drain point, after their pages had been
    written again (8.6 % of the copies dropped by the byte guard)."""
    rescue_env(monkeypatch)
    monkeypatch.setenv(l1_exclusive.APPLY_BLOCKS_ENV, "2")
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink, ops = FakeSink(), FakeOps()
        presaver, kvm = engage(worker, NoLookups(), ops, sink)
        tokens = prompt(1000, 3)
        commit_with_pages(presaver, kvm, worker, sink, tokens, [3, 5, 7])
        iterate(worker, kvm)
        # Evicted after the after-schedule drain (or while a drain point was skipped): the next drain point takes
        # the removals in two parts; every one is copied before that drain point returns.
        sink.push(removed(tokens, [2, 1, 0]))
        iterate(worker, kvm)
        assert sum(copy.pages for copy in ops.copies) == 3
        for slot in (3, 5, 7):
            device.scribble(slot)  # the pages' next owner
        wait_for(lambda: presaver._stats.guard["checked"] == 3)
        assert presaver._stats.guard["dropped"] == 0
        iterate(worker, kvm)  # the drain's last part: the removals are counted
        assert presaver.mirror.counts["removed_rescued"] == 3 and not presaver._backlog


def test_the_after_schedule_drain_applies_only_removals(fake_store, l1_env, monkeypatch):
    rescue_env(monkeypatch)
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink, ops = FakeSink(), FakeOps()
        presaver, kvm = engage(worker, NoLookups(), ops, sink)
        old, new = prompt(1000, 2), prompt(2000, 3)
        commit_with_pages(presaver, kvm, worker, sink, old, [1, 2])
        iterate(worker, kvm)
        # A commit made while scheduling and the evictions of the allocations: the stored run waits for the next
        # iteration (its blocks are not tracked yet), the evicted blocks are rescued now.
        sink.push(stored(new), removed(old, [1, 0]))
        worker.start_load_kv("load stream")
        assert presaver.mirror.counts["removed_rescued"] == 2
        assert not any(w in presaver.mirror.nodes for w in wires(new))
        iterate(worker, kvm)
        assert all(w in presaver.mirror.nodes for w in wires(new)) and not presaver._backlog


def test_stored_runs_are_taken_in_within_a_time_budget_one_part_at_least(
    fake_store, l1_env, monkeypatch
):
    monkeypatch.setenv(l1_exclusive.APPLY_MS_ENV, "0")
    monkeypatch.setattr(l1_exclusive, "APPLY_PART", 2)
    with make_worker(fake_store, DeviceMemory()) as worker:
        sink = FakeSink()
        presaver, kvm = engage(worker, NoLookups(), sink=sink)
        tokens = prompt(1000, 6)
        sink.push(stored(tokens))
        iterate(worker, kvm)
        # No time to spare: one part of two blocks per iteration, the rest waits in order.
        assert len(presaver.mirror.nodes) == 2 and presaver._backlog_blocks == 4
        iterate(worker, kvm, 2)
        assert len(presaver.mirror.nodes) == 6 and not presaver._backlog


def test_removals_go_ahead_of_waiting_stored_runs(fake_store, l1_env, monkeypatch):
    rescue_env(monkeypatch)
    monkeypatch.setenv(l1_exclusive.APPLY_BLOCKS_ENV, "2")
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink, ops = FakeSink(), FakeOps()
        presaver, kvm = engage(worker, NoLookups(), ops, sink)
        old = prompt(1000, 2)
        commit_with_pages(presaver, kvm, worker, sink, old, [1, 2], request_id=1)
        iterate(worker, kvm)
        burst, again = prompt(2000, 6), prompt(3000, 1)
        sink.push(stored(again))
        iterate(worker, kvm)
        node = presaver.mirror.nodes[wires(again)[0]]
        # A burst of stored blocks, the eviction it causes, and block `again` detached and attached again.
        sink.push(stored(burst), removed(old, [1, 0]), removed(again, [0]), stored(again))
        worker.start_load_kv("load stream")
        mirror = presaver.mirror
        # The evicted blocks were taken out (and rescued) although most of the burst still waits ...
        assert presaver._backlog and mirror.counts["removed_rescued"] == 2
        assert presaver._stats.removed_ahead == 2 and not any(w in mirror.nodes for w in wires(old))
        # ... but a removal a waiting stored event undoes stays in order.
        assert mirror.nodes[wires(again)[0]] is node
        iterate(worker, kvm, 4)
        assert not presaver._backlog and mirror.nodes[wires(again)[0]] is node
        assert mirror.counts["restored"] == 1


def test_a_drain_cut_between_a_removal_and_its_restore_keeps_the_node(
    fake_store, l1_env, monkeypatch
):
    monkeypatch.setenv(l1_exclusive.APPLY_BLOCKS_ENV, "1")
    with make_worker(fake_store, DeviceMemory()) as worker:
        sink, matcher = FakeSink(), FakeMatcher()
        presaver, kvm = engage(worker, matcher, sink=sink)
        tokens = prompt(1000, 2)
        commit(presaver, kvm, worker, sink, matcher, tokens, [3, 5], request_id=1)
        iterate(worker, kvm, 2)
        node = presaver.mirror.nodes[wires(tokens)[1]]
        # One drain: block 1 detached and attached again (a rebase), cut by the bound into two parts.
        sink.push(removed(tokens, [1]), stored(tokens, first=1))
        iterate(worker, kvm, 3)
        assert presaver.mirror.nodes[wires(tokens)[1]] is node
        counts = presaver.mirror.counts
        assert (
            counts["removed"] == 0
            and counts["restored"] == 1
            and presaver.mirror.removed_total == 0
        )


class HoldingMatcher(FakeMatcher):
    """The locked resolver's shape: one call per path for every group, and only for blocks a request holds."""

    requires_hold = True

    def match_groups(self, tokens, groups):
        return [self(tokens, group) for group in groups]


def test_locked_resolution_takes_only_blocks_a_request_holds(fake_store, l1_env):
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink, matcher = FakeSink(), HoldingMatcher()
        presaver, kvm = engage(worker, matcher, sink=sink)
        held, loose = prompt(1000, 2), prompt(2000, 2)
        matcher.add(held, [1, 2])
        matcher.add(loose, [3, 4])
        presaver.hold(1, chain(held), 2)
        sink.push(stored(held), stored(loose))
        iterate(worker, kvm, 2)
        mirror = presaver.mirror
        assert all(mirror.nodes[w].resolved for w in wires(held))
        assert not any(mirror.nodes[w].resolved for w in wires(loose))
        assert mirror.counts["resolve_unheld"] == 2 and not mirror.pending


class FakeCache:
    def __init__(self, matched, pages, log):
        self.num_committed_tokens = matched
        self._pages = pages
        self._log = log

    def get_aggregated_page_indices(self, group, valid_only=False):
        self._log.append(("pages", group))
        return list(self._pages[group])

    def close(self):
        self._log.append(("close",))


def test_kv_cache_matcher_reads_a_transient_cache_and_always_closes_it():
    log = []
    tpb = TPB

    class Impl:
        def create_kv_cache(self, scope, tokens):
            log.append(("create", list(tokens)))
            if list(tokens)[0] == 13:
                raise RuntimeError("no")
            return FakeCache(2 * tpb + 1, {0: [7, -1, 9, 11], 1: [4, 5, 6, 8]}, log)

    matcher = l1_exclusive.KvCacheMatcher(Impl(), tpb)
    tokens = array("i", prompt(1, 3)).tobytes()
    out = matcher.match_groups(tokens, (0, 1))
    # Whole blocks matched only (2 of 3), a page per block or None.
    assert out == [(2 * tpb, [(7, tpb), None]), (2 * tpb, [(4, tpb), (5, tpb)])]
    assert log[0] == ("create", prompt(1, 3)) and log[-1] == ("close",)
    with pytest.raises(RuntimeError):
        matcher.match_groups(array("i", [13] * tpb).tobytes(), (0,))
    assert matcher.requires_hold and not l1_exclusive.NativeMatcher.requires_hold
    # With the manager's reuse match backoff (a drafter's lookahead), the match stops short of the path's last block
    # by at most that many tokens; the cache holds that block's page all the same.
    matcher.backoff = (
        tpb - 1
    )  # the fake matched 2 blocks and 1 token of 3 blocks: tpb - 1 tokens short
    out = matcher.match_groups(tokens, (0, 1))
    assert out == [(3 * tpb, [(7, tpb), None, (9, tpb)]), (3 * tpb, [(4, tpb), (5, tpb), (6, tpb)])]
    matcher.backoff = (
        tpb - 2
    )  # shorter than the backoff explains: the last block is not vouched for
    assert matcher.match_groups(tokens, (1,)) == [(2 * tpb, [(4, tpb), (5, tpb)])]


def test_presaver_hands_the_managers_match_backoff_to_the_locked_resolver(
    fake_store, l1_env, monkeypatch
):
    monkeypatch.setenv(l1_exclusive.RESOLVE_ENV, "cache")
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        presaver = worker.l1_presaver
        presaver._ops = FakeOps()
        kvm = SimpleNamespace(
            impl=object(), l1_exclusive_event_sink=FakeSink(), reuse_match_backoff=3
        )
        worker.l1_presave(kvm, "current", "execution")
        assert isinstance(presaver._matcher, l1_exclusive.KvCacheMatcher)
        assert presaver._matcher.backoff == 3


def test_unlocked_resolution_is_refused_beside_the_cross_worker_pin_thread(
    fake_store, l1_env, monkeypatch
):
    from tensorrt_llm._torch.pyexecutor.connectors.l1_peer import global_settings

    device = DeviceMemory()
    # Unset: the unlocked lookup where the executor thread is the manager's only caller ...
    with make_worker(fake_store, device) as worker:
        assert worker.l1_presaver._settings.resolver == "introspection"
    # ... the locked one beside the cross-worker pin thread, asked for or not.
    monkeypatch.setattr(global_settings, "l1_global_enabled", lambda: True)
    for asked in ("", "introspection", "cache"):
        monkeypatch.setenv(l1_exclusive.RESOLVE_ENV, asked)
        with make_worker(fake_store, device) as worker:
            assert worker.l1_presaver._settings.resolver == "cache"


class SlowEvent(FakeEvent):
    def __init__(self, name):
        super().__init__(name)
        self.done = False

    def query(self):
        return self.done


def test_a_block_is_picked_only_once_its_producing_writes_are_known_done(fake_store, l1_env):
    """cf8970e340's rule holds by construction: the reference's copy waits for the storing iteration's marker, and a
    block becomes selectable only when that copy completed, so a pre-save never waits behind the in-flight forward."""
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink, ops, matcher = FakeSink(), FakeOps(), FakeMatcher()
        events = []

        def slow_sample(dsts, srcs, lens, *, after, fence):
            for dst, src, size in zip(dsts, srcs, lens):
                ctypes.memmove(dst, src, size)
            events.append(SlowEvent("samples"))
            return events[-1]

        ops.sample = slow_sample
        presaver, kvm = engage(worker, matcher, ops, sink)
        tokens = prompt(1000, 2)
        commit(presaver, kvm, worker, sink, matcher, tokens, [3, 5], request_id=1)
        iterate(worker, kvm, 3)
        assert ops.copies == [] and len(presaver._sample_batches) == 1
        events[0].done = True
        iterate(worker, kvm)
        assert len(ops.copies) == 1


def test_a_reference_landing_after_its_node_was_reused_is_dropped(fake_store, l1_env, monkeypatch):
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import l1_mirror

    monkeypatch.setattr(l1_mirror, "RECYCLE_AFTER_ITERS", 1)
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        sink, ops, matcher = FakeSink(), FakeOps(), FakeMatcher()
        events = []

        def slow_sample(dsts, srcs, lens, *, after, fence):
            events.append(SlowEvent("samples"))
            return events[-1]

        ops.sample = slow_sample
        presaver, kvm = engage(worker, matcher, ops, sink)
        a, b = prompt(1000, 1), prompt(2000, 1)
        matcher.add(a, [3])
        matcher.add(b, [4])
        sink.push(stored(a))
        iterate(worker, kvm)  # resolved; its reference is still being copied
        node = presaver.mirror.nodes[wires(a)[0]]
        sink.push(removed(a, [0]))
        iterate(worker, kvm, 2)
        sink.push(stored(b))
        iterate(
            worker, kvm
        )  # the node now stands for b (resolved too, its own reference on the way)
        assert presaver.mirror.nodes[wires(b)[0]] is node and node.epoch == 1
        events[0].done = True
        iterate(worker, kvm)
        assert node.ref is None  # a's reference was not taken for b
        events[1].done = True
        iterate(worker, kvm)
        assert node.resolved and node.slots == (4,)


def test_presave_turns_itself_off_without_a_private_sink(fake_store, l1_env):
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        presaver = worker.l1_presaver
        presaver._ops = FakeOps()
        worker.l1_presave(SimpleNamespace(impl=object(), l1_exclusive_event_sink=None), None, None)
        assert not presaver.engaged
        assert worker.l1_presaver is None and worker.l1_presave is None


@pytest.mark.parametrize("copy_on_save", [None, "1"])
def test_off_by_default_is_a_strict_no_op(fake_store, copy_on_save, monkeypatch):
    """Switch unset: no pre-saver, no executor hook, the scheduler writes full-attention pages through."""
    if copy_on_save:
        monkeypatch.setenv(worker_module.COPY_ON_SAVE_ENV, copy_on_save)
        set_sizes(monkeypatch, ring_pages=64, window_pages=16, iter_pages=16)
    device = DeviceMemory()
    with make_worker(fake_store, device) as worker:
        assert worker.l1_presaver is None and worker.l1_presave is None
        scheduler = MooncakeStoreConnectorScheduler(make_llm_args())
        scheduler._worker = worker
        tokens = prompt(1000, 3)
        scheduler.get_num_new_matched_tokens(make_request(1, tokens), 0)
        metadata = scheduler.build_connector_meta(
            SchedulerOutput(new_requests=[request_data(1, tokens, [[4, 5, 6]])])
        )
        assert [page.page_index for page in metadata.saves[0].pages] == [4, 5, 6]


def test_switch_without_copy_on_save_stays_write_through(fake_store, monkeypatch):
    monkeypatch.setenv(l1_exclusive.L1_EXCLUSIVE_ENV, "1")
    with make_worker(fake_store, DeviceMemory()) as worker:
        assert worker.l1_presaver is None and worker.l1_presave is None


# ---- the scheduler side ----


class FakePresaver:
    engaged = True

    def __init__(self):
        self.holds = []
        self.hold_details = []
        self.releases = []
        self.promotions = []

    def covers(self, hashes):
        return hashes.seed == DEFAULT_SEED

    def hold(self, request_id, hashes, upto, pages=None, stored=None, promoted=None, first_tokens=None):
        self.holds.append((request_id, list(hashes[:upto])))
        self.hold_details.append(
            (
                request_id,
                None if pages is None else {g: list(p) for g, p in pages.items()},
                stored,
                promoted,
            )
        )

    def release(self, request_id, pages=None):
        self.releases.append((request_id, pages))

    def note_promotion(self, request_id, end_hash, blocks):
        self.promotions.append((request_id, end_hash, blocks))
        return True


class FakeLeaderWorker:
    """The lookup service, with one sliding-window group (window: the last block) when asked for."""

    def __init__(self, presaver, windowed=(), hit_blocks=0):
        self.l1_presaver = presaver
        self.windowed_group_ids = tuple(windowed)
        self.hit_blocks = hit_blocks

    def count_prefix_hit(self, block_hashes):
        return min(self.hit_blocks, len(block_hashes))

    def find_prefix_hit(self, block_hashes, first_block, rewind_tokens=0, record_stats=True):
        return PrefixHit(min(self.hit_blocks, len(block_hashes)), outcome="full")

    def sink_blocks(self, layer_group_id):
        return 0

    def stale_blocks(self, layer_group_id, history_length):
        return 0, max(0, history_length // TPB - 1)


def make_request(request_id, tokens, cache_salt=None):
    return SimpleNamespace(
        request_id=request_id,
        cache_salt=cache_salt,
        lora_task_id=None,
        multimodal_hashes=None,
        multimodal_positions=None,
        multimodal_lengths=None,
        get_tokens=lambda _beam=0, _tokens=tuple(tokens): list(_tokens),
        is_context_init_state=True,
        is_last_context_chunk=True,
        context_current_position=0,
        context_chunk_size=len(tokens),
    )


def request_data(request_id, new_tokens, pages_by_group):
    return RequestData(
        request_id=request_id,
        new_tokens=list(new_tokens),
        new_block_ids=list(pages_by_group[0]),
        computed_position=0,
        num_scheduled_tokens=len(new_tokens),
        new_block_ids_by_layer_group=[list(pages) for pages in pages_by_group],
    )


def make_scheduler(presaver, **kwargs):
    scheduler = MooncakeStoreConnectorScheduler(make_llm_args())
    scheduler._worker = FakeLeaderWorker(presaver, **kwargs)
    return scheduler


@pytest.mark.parametrize("presaver", [None, FakePresaver()], ids=["off", "on"])
def test_scheduler_keeps_window_saves_and_drops_full_attention_write_through(
    store_config, presaver
):
    scheduler = make_scheduler(presaver, windowed=(1,))
    tokens = prompt(1000, 3)
    scheduler.get_num_new_matched_tokens(make_request(1, tokens), 0)
    pages = [[4, 5, 6], [BAD_PAGE_INDEX, BAD_PAGE_INDEX, 9]]
    metadata = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[request_data(1, tokens, pages)])
    )
    saved = [(page.layer_group_id, page.page_index) for page in metadata.saves[0].pages]
    # The prompt-end window is saved either way.
    assert (1, 9) in saved
    if presaver is None:
        assert sorted(saved) == [(0, 4), (0, 5), (0, 6), (1, 9)]
    else:
        assert saved == [(1, 9)]
        assert presaver.holds == [(1, list(chain(tokens)))]
        assert metadata.saves[0].end_block == 3


def test_scheduler_writes_other_scopes_through(store_config):
    presaver = FakePresaver()
    scheduler = make_scheduler(presaver)
    tokens = prompt(1000, 2)
    scheduler.get_num_new_matched_tokens(make_request(1, tokens, cache_salt="tenant"), 0)
    metadata = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[request_data(1, tokens, [[4, 5]])])
    )
    assert [page.page_index for page in metadata.saves[0].pages] == [4, 5]
    assert presaver.holds == []
    assert chain(tokens, ReuseScope(cache_salt="tenant")) == metadata_hashes(metadata)


def metadata_hashes(metadata):
    return [page.block_hash for page in metadata.saves[0].pages]


def test_scheduler_releases_with_the_final_pages(store_config):
    presaver = FakePresaver()
    scheduler = make_scheduler(presaver)
    tokens = prompt(1000, 2)
    request = make_request(1, tokens)
    scheduler.get_num_new_matched_tokens(request, 0)
    scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[request_data(1, tokens, [[4, 5]])])
    )
    scheduler.request_finished_by_layer_group(request, [[4, 5]])
    assert presaver.releases[0] == (1, [[4, 5]])
    scheduler.request_reset(make_request(2, tokens))
    assert presaver.releases[-1] == (2, None)


def test_scheduler_notes_promotions_of_asynchronous_loads(store_config):
    presaver = FakePresaver()
    scheduler = make_scheduler(presaver, hit_blocks=2)
    tokens = prompt(1000, 4)
    request = make_request(1, tokens)
    for reservation, is_async in ((5, True), (6, False)):
        promised, _ = scheduler.reserve_prefix(request, 0, reservation)
        assert promised == 2 * TPB
        load = PrefixLoad(
            reservation_id=reservation,
            request_id=1,
            start=0,
            end=2 * TPB,
            is_async=is_async,
            block_ids_by_layer_group=[[4, 5, 6, 7]],
            tokens=tokens,
            cache_salt=None,
        )
        scheduler.build_connector_meta(SchedulerOutput(prefix_loads=[load]))
    assert presaver.promotions == [(1, chain(tokens)[1], 2)]


def test_scheduler_holds_with_the_page_table_and_what_the_store_holds(store_config):
    presaver = FakePresaver()
    scheduler = make_scheduler(presaver, hit_blocks=2)
    tokens = prompt(1000, 4)
    request = make_request(1, tokens)
    promised, is_async = scheduler.reserve_prefix(request, 0, 5)
    assert promised == 2 * TPB
    load = PrefixLoad(
        reservation_id=5,
        request_id=1,
        start=0,
        end=2 * TPB,
        is_async=True,
        block_ids_by_layer_group=[[4, 5, 6, 7]],
        tokens=tokens,
        cache_salt=None,
    )
    scheduler.build_connector_meta(
        SchedulerOutput(prefix_loads=[load], new_requests=[request_data(1, tokens, [[4, 5, 6, 7]])])
    )
    # Pages by block from the request's page table; the lookup found blocks [0, 2) stored, and the asynchronous load
    # of those two promoted them (their store copy is demoted).
    assert presaver.hold_details[-1] == (1, {0: [4, 5, 6, 7]}, (0, 2), (0, 2))


# ---- demotion ----


class FakeSocket:
    def __init__(self):
        self.sent = []

    def send_multipart(self, frames, flags=0):
        self.sent.append(list(frames))

    def close(self, linger=0):
        pass


def make_publisher(rank=3):
    publisher = object.__new__(eviction.EndpointPublisher)
    publisher._worker = SimpleNamespace(_rank=rank)
    publisher._lock = threading.Lock()
    publisher._socket = FakeSocket()
    publisher._context = SimpleNamespace(term=lambda: None)  # closed with the worker
    publisher._again = RuntimeError
    publisher._noblock = 0
    publisher.dropped = 0
    publisher.demoted = 0
    return publisher


def test_publisher_sends_a_demotion_frame():
    publisher = make_publisher()
    publisher.demote(b"\x01" * 16, 5)
    (frames,) = publisher._socket.sent
    assert frames[0] == eviction.DEMOTE_MAGIC and frames[2] == b""
    assert json.loads(frames[1]) == {"uid": "01" * 16, "blocks": 5, "rank": 3}
    assert publisher.demoted == 1


def test_presaver_demotes_only_ends_whose_full_attention_blocks_all_landed(fake_store, l1_env):
    device = DeviceMemory(groups=2)
    with make_worker(fake_store, device) as worker:
        presaver, _ = engage(worker, FakeMatcher())
        publisher = make_publisher()
        worker.endpoint_publisher = publisher
        hashes = chain(prompt(1000, 4))

        def load(request_id, groups, blocks):
            return RequestTransfers(
                request_id, [PageTransfer(hashes[b], g, b) for g in groups for b in blocks]
            )

        presaver.note_promotion(1, hashes[3], 2)
        presaver.on_load_landed(load(1, (0, 1), (2, 3)), True)
        presaver.note_promotion(2, hashes[3], 2)
        presaver.on_load_landed(load(2, (0,), (2, 3)), True)  # one group missing
        presaver.note_promotion(3, hashes[3], 2)
        presaver.on_load_landed(load(3, (0, 1), (2, 3)), False)  # failed
        presaver.on_load_landed(load(4, (0, 1), (2, 3)), True)  # never noted
        assert [json.loads(frames[1])["uid"] for frames in publisher._socket.sent] == [
            hashes[3].hex()
        ]
        assert presaver._stats.demotes == 1 and presaver._stats.demotes_partial == 1


def test_presaver_notes_no_promotion_without_an_evictor_or_when_demotion_is_off(
    fake_store, l1_env, monkeypatch
):
    with make_worker(fake_store, DeviceMemory()) as worker:
        presaver, _ = engage(worker, FakeMatcher())
        presaver.note_promotion(1, b"\x00" * 16, 1)
        assert presaver._promotions == {}
    monkeypatch.setenv(l1_exclusive.DEMOTE_ENV, "0")
    with make_worker(fake_store, DeviceMemory()) as worker:
        presaver, _ = engage(worker, FakeMatcher())
        worker.endpoint_publisher = make_publisher()
        presaver.note_promotion(1, b"\x00" * 16, 1)
        assert presaver._promotions == {}


def unit_frames(hashes, end, window_blocks):
    return eviction.endpoint_message(
        end_block=end,
        resume_block=0,
        hashes=hashes,
        unit_blocks={1: window_blocks},
        commit={1: window_blocks[-1]},
        namespaces={0: "ns/lg0", 1: "ns/lg1"},
        bytes_per_page={0: 100, 1: 10},
        window_groups=(1,),
        tokens_per_block=TPB,
        clean=True,
        gc_end=0,
        rank=0,
    )


def make_evictor(fill, answers=None):
    removed_keys = []

    def remove(keys):
        removed_keys.extend(keys)
        return [(answers or {}).get(key, 0) for key in keys]

    evictor = eviction.PoolEvictor(remove, lambda: fill, high=0.9, low=0.8)
    return evictor, removed_keys


def receive(evictor, frames):
    evictor.receive(json.loads(frames[1]), frames[2])


def test_evictor_demotion_removes_only_unshared_full_attention_blocks_first():
    shared = chain(prompt(1000, 2))
    a = chain(prompt(1000, 2) + prompt(2000, 2))
    b = chain(prompt(1000, 2) + prompt(3000, 2))
    assert list(a[:2]) == list(shared) == list(b[:2])
    # B is the older end: plain LRU would evict it first.
    evictor, removed_keys = make_evictor((950, 1000))
    receive(evictor, unit_frames(b, 4, [3]))
    receive(evictor, unit_frames(a, 4, [3]))
    evictor.demote({"uid": a[3].hex(), "blocks": 2, "rank": 0})
    assert evictor.stats["demote_queued"] == 1
    freed = evictor.run_pass()
    # Need 150 B: A's two unshared full-attention blocks (200 B) cover it, no window page and nothing of B goes.
    assert removed_keys == [f"ns/lg0/{a[3].hex()}", f"ns/lg0/{a[2].hex()}"]
    assert freed == 200 and evictor.stats["units_evicted"] == 0
    assert a[3] in evictor.index.units and b[3] in evictor.index.units
    assert evictor.stats["demoted_units"] == 1 and evictor.stats["demoted_bytes"] == 200


def test_evictor_demotion_is_conservative():
    a = chain(prompt(1000, 4))
    leased = f"ns/lg0/{a[3].hex()}"
    evictor, removed_keys = make_evictor((850, 1000), {leased: eviction.OBJECT_HAS_LEASE})
    receive(evictor, unit_frames(a, 4, [3]))
    # Unknown ends, or ends shallower than what the load brought, are ignored.
    evictor.demote({"uid": "ab" * 16, "blocks": 1})
    evictor.demote({"uid": a[3].hex(), "blocks": 9})
    assert evictor.stats["demote_unknown"] == 2 and not evictor.demoted
    evictor.demote({"uid": a[3].hex(), "blocks": 4})
    evictor.demote({"uid": a[3].hex(), "blocks": 4})
    assert len(evictor.demoted) == 1
    # Below the high watermark nothing is removed.
    assert evictor.run_pass() == 0 and removed_keys == []
    evictor._fill = lambda: (950, 1000)
    evictor.run_pass()
    # A leased block stays and is not retried as garbage (a pre-save may store it again).
    assert leased in removed_keys and leased not in evictor.garbage
    assert evictor.stats["demote_leased"] == 1
    assert not any("/lg1/" in key for key in removed_keys[:4])


# ---- the executor hook and the KV cache manager switch ----


def test_executor_hook_runs_the_presave_with_both_streams(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a, **_k: "current")
    calls = []
    worker = SimpleNamespace(l1_presave=lambda *args: calls.append(args))
    executor = SimpleNamespace(
        _kv_connector_moves_kv=True,
        kv_connector_manager=SimpleNamespace(worker=worker),
        kv_cache_manager="kvm",
        execution_stream="execution",
    )
    hook = MethodType(PyExecutor._kv_connector_l1_presave, executor)
    hook()
    assert calls == [("kvm", "current", "execution")]
    worker.l1_presave = None
    hook()
    executor.kv_connector_manager = SimpleNamespace(worker=SimpleNamespace())
    hook()
    executor._kv_connector_moves_kv = False
    hook()
    assert len(calls) == 1


def test_kv_cache_manager_attaches_the_sink_under_the_same_switch():
    import tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 as kvcm

    source = Path(kvcm.__file__).read_text()
    assert f'"{l1_exclusive.L1_EXCLUSIVE_ENV}"' in source
    assert "self.l1_exclusive_event_sink" in source
