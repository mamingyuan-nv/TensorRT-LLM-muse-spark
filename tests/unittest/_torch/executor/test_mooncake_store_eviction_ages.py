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
"""The pool evictor's measured LRU eviction age (eviction_ages.py, eviction.py), a diagnostic in its 30 s report.

What matters:
* only ordinary ends count (clean, not small), each at its age since its last push into the LRU order;
* measuring moves no end: the order and the small-end lead are what they were;
* the report's field, which the post-run readout parses: absent until MIN_SAMPLES evictions, then exactly
  "median LRU eviction age <s> s (last <n> ordinary ends evicted)" over the last WINDOW of them.

No GPU and no Mooncake: the store is an in-process dict (bytes per key), the evictor is the real one in process, and the
clock is a number the test moves.
"""

import json

import pytest

from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import eviction
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.eviction_ages import EvictionAges
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import BlockHashChain, ReuseScope

pytestmark = pytest.mark.cpu_only

TPB = 4
WIN, FA = 0, 1  # layer groups as in Muse Spark: lg0 sliding window, lg1 full attention
NS = {WIN: "ns/lg0", FA: "ns/lg1"}
FA_BYTES, WIN_BYTES = 64, 30


def tokens(base: int, blocks: int) -> list:
    return list(range(base, base + blocks * TPB))


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class Pool:
    """Bytes per key, the real evictor over them, and a context rank's saves sent through the evictor's handler."""

    def __init__(self, *, small_tokens=0, small_s=300.0):
        self.data = {}
        self.clock = Clock()
        self.evictor = eviction.PoolEvictor(
            self.batch_remove, lambda: (sum(self.data.values()), 1 << 40), high=0.9, low=0.8, clock=self.clock,
            demote_small_tokens=small_tokens, demote_small_s=small_s,
        )

    def batch_remove(self, keys, force=False):
        return [eviction.OBJECT_NOT_FOUND if self.data.pop(key, None) is None else 0 for key in keys]

    def save(self, toks, *, clean=True) -> eviction.EndpointUnit:
        """A prompt's saves land (every full-attention block, the window at its end), then its endpoint: its end."""
        chain = BlockHashChain(TPB, ReuseScope())
        chain.extend(toks)
        hashes = list(chain.hashes)
        end = len(hashes)
        for block_hash in hashes:
            self.data.setdefault(f"{NS[FA]}/{block_hash.hex()}", FA_BYTES)
        self.data.setdefault(f"{NS[WIN]}/{hashes[-1].hex()}", WIN_BYTES)
        frames = eviction.endpoint_message(
            end_block=end, resume_block=0, hashes=hashes, unit_blocks={WIN: [end - 1]}, commit={WIN: end - 1},
            namespaces=NS, bytes_per_page={WIN: WIN_BYTES, FA: FA_BYTES}, window_groups=(WIN,), tokens_per_block=TPB,
            clean=clean, gc_end=0, rank=0,
        )
        self.evictor.receive(json.loads(frames[1]), frames[2])
        return self.evictor.index.units[hashes[-1]]


def test_an_ordinary_end_counts_at_its_age_since_its_last_push_and_measuring_moves_no_end():
    pool = Pool(small_tokens=5 * TPB, small_s=300.0)  # ends under 5 blocks are small, ordered 300 s older
    evictor = pool.evictor
    head = pool.save(tokens(1, 6))
    pool.clock.now += 100.0
    longer = pool.save(tokens(1, 6) + tokens(10 ** 6, 2))  # its prefix is `head`, which it re-ages
    assert head.stamp == longer.stamp == head.priority == pool.clock.now
    pool.clock.now += 200.0
    assert evictor.evict_unit(head, pool.clock()) is not None
    assert list(evictor.ages.ages) == [200.0]  # since the longer end was indexed, not since its own save
    small = pool.save(tokens(2 * 10 ** 6, 2))
    dirty = pool.save(tokens(3 * 10 ** 6, 6), clean=False)
    assert small.priority == pool.clock.now - 300.0 and dirty.priority == float("-inf")  # the order as before
    pool.clock.now += 50.0
    assert evictor.evict_unit(small, pool.clock()) is not None  # small ends do not count ...
    assert evictor.evict_unit(dirty, pool.clock()) is not None  # ... nor unclean ones
    assert list(evictor.ages.ages) == [200.0]


def test_the_report_names_the_median_once_enough_ordinary_ends_were_evicted():
    pool = Pool()
    evictor = pool.evictor
    for i in range(EvictionAges.MIN_SAMPLES):
        assert "eviction age" not in evictor.report(0, 1)
        unit = pool.save(tokens(10_000 * (i + 1), 6))
        assert evictor.evict_unit(unit, pool.clock() + 200.0) is not None
    assert f"; median LRU eviction age 200 s (last {EvictionAges.MIN_SAMPLES} ordinary ends evicted)" in \
        evictor.report(0, 1)


def test_the_median_is_over_the_last_window():
    ages = EvictionAges()
    for _ in range(ages.WINDOW):
        ages.add(10.0)
    assert ages.median == 10.0
    for _ in range(ages.WINDOW // 2 + 1):
        ages.add(50.4)
    assert len(ages.ages) == ages.WINDOW and ages.median == 50.4  # reported in whole seconds
    assert ages.report() == f"; median LRU eviction age 50 s (last {ages.WINDOW} ordinary ends evicted)"
