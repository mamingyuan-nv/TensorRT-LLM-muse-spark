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
"""Unit tests for the Mooncake store connector's fork snapshots (TRTLLM_MOONCAKE_STORE_FORK_SNAPSHOT).

A request whose lookup finds no window at its full-attention end P stores the window at P in the pass that computes
P. These pin what that may and may not change: nothing with the knob off; with it on, the very pages and endpoint unit
a prompt ending at P lists, from the pass whose chunk holds P, subject to the minimum depth, the rate limit and the
existing-window probe; a vetoed pass lists it again; the endpoint GC keeps it; the evictor indexes it without small-unit
demotion; the worker publishes it when its save item is done.

No GPU and no Mooncake: the leader's worker is a fake answering the layout and lookup questions for one
sliding-window group (window 16 tokens, 4 tokens a block) and one full-attention group, and the page indices are the
ones a KV cache manager would report (the window's passed blocks masked). Nothing here touches CUDA, so the tests run
the same on a host with or without a device.
"""

import json
import threading
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import (
    RequestData,
    SchedulerOutput,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import (
    fork_snapshot as fork_snapshot_module,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.eviction import (
    EndpointPublisher,
    PoolEvictor,
    endpoint_message,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.fork_snapshot import (
    FORK_SNAPSHOT_ENV,
    FORK_SNAPSHOT_MIN_GAIN_ENV,
    FORK_SNAPSHOT_MIN_TOKENS_ENV,
    FORK_SNAPSHOT_PER_MIN_ENV,
    FORK_SNAPSHOT_SKIP_EXISTING_ENV,
    ForkSnapshots,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import BlockHashChain
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import (
    EndpointRef,
    PageTransfer,
    RequestTransfers,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import (
    ENDPOINT_GC_EXACT_ENV,
    EVICTOR_ENV,
    LOOKUP_CACHE_ENV,
    REBASE_DETECT_ENV,
    SAVE_DEDUPE_ENV,
    WINDOW_REWIND_TAIL_ENV,
    WINDOW_REWIND_TAIL_TOKENS_ENV,
    MooncakeStoreConnectorScheduler,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.worker import (
    COPY_ON_SAVE_ENV,
    ENDPOINT_GC_ENV,
    RESAVE_MIN_TOKENS_ENV,
    MooncakeStoreConnectorWorker,
    PrefixHit,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX

pytestmark = pytest.mark.cpu_only

TPB = 4
WINDOW_TOKENS = 16
WINDOW_GROUP, FA_GROUP = 0, 1
WINDOW_PAGE_BYTES, FA_PAGE_BYTES = 3072, 1024
#: The prefix every test request shares: 10 blocks, so a fork after it is at P = 10.
SHARED = list(range(1000, 1040))
P = 10


def prompt(seed: int, blocks: int, shared=SHARED) -> list:
    """`shared` followed by tokens of `seed`'s own, `blocks` whole blocks in all."""
    return list(shared) + [seed * 100_000 + i for i in range(blocks * TPB - len(shared))]


def chain_of(tokens) -> BlockHashChain:
    chain = BlockHashChain(TPB)
    chain.extend(tokens)
    return chain


# ---- fakes ----


class FakeWindowWorker:
    """The leader's view of the process-local worker: layout, lookups, window probes, endpoint publishing fields."""

    windowed_group_ids = (WINDOW_GROUP,)

    def __init__(self, sinks: int = 0):
        self.sinks = sinks
        #: What the next lookup answers.
        self.hit = PrefixHit(0, outcome="fa_miss", fa_end=0)
        #: (layer group, block hash) of window pages the fake pool holds.
        self.stored = set()
        self.window_probes = []
        self._namespaces = {
            WINDOW_GROUP: SimpleNamespace(prefix="ns/lg0", bytes_per_page=WINDOW_PAGE_BYTES),
            FA_GROUP: SimpleNamespace(prefix="ns/lg1", bytes_per_page=FA_PAGE_BYTES),
        }
        # Read by EndpointPublisher.
        self._addressing = SimpleNamespace(tokens_per_block=TPB)
        self._endpoint_gc = False
        self._rank = 0

    def sink_blocks(self, layer_group_id):
        return self.sinks if layer_group_id == WINDOW_GROUP else 0

    def stale_blocks(self, layer_group_id, history_length):
        """AttnLifeCycle.get_stale_range: the live window is [h + 1 - W, h]."""
        if layer_group_id != WINDOW_GROUP:
            return 0, 0
        start = min(-(-history_length // TPB), self.sinks)
        return start, max(start, (history_length + 1 - WINDOW_TOKENS) // TPB)

    def find_prefix_hit(self, block_hashes, first_block, rewind_tokens=0, record_stats=True):
        return self.hit

    def count_prefix_hit(self, block_hashes):
        return 0

    def count_stored_full_attention(self, block_hashes):
        return 0

    def window_blocks_stored(self, block_hashes, blocks_by_group):
        self.window_probes.append({g: list(b) for g, b in blocks_by_group.items()})
        return {
            g: {b for b in blocks if (g, bytes(block_hashes[b])) in self.stored}
            for g, blocks in blocks_by_group.items()
        }


def make_request(request_id, tokens):
    """The `LlmRequest` fields the leader reads."""
    return SimpleNamespace(
        request_id=request_id,
        cache_salt=None,
        lora_task_id=None,
        multimodal_hashes=None,
        multimodal_positions=None,
        multimodal_lengths=None,
        get_tokens=lambda _beam=0, _tokens=tuple(tokens): list(_tokens),
        is_context_init_state=True,
        is_last_context_chunk=False,
        context_current_position=0,
        context_chunk_size=None,
    )


class Prefill:
    """One request's prompt scheduled chunk by chunk, with the page indices the KV cache would report."""

    def __init__(self, worker, request_id, tokens, chunk_tokens, *, start=0):
        self.worker = worker
        self.request = make_request(request_id, tokens)
        self.tokens = list(tokens)
        self.chunk = chunk_tokens
        self.position = start
        self.first = True
        #: (layer group, block) the cache reports no page for, on top of the window's passed blocks.
        self.masked = set()

    @property
    def done(self) -> bool:
        return self.position >= len(self.tokens)

    def page(self, layer_group_id, block):
        return self.request.request_id * 10_000 + layer_group_id * 1_000 + block

    def pages(self, chunk_start, chunk_end):
        """A page for every block up to the chunk's end; window blocks the window passed at the chunk start masked."""
        blocks = -(-chunk_end // TPB)
        _, held_from = self.worker.stale_blocks(WINDOW_GROUP, chunk_start)
        window = [
            self.page(WINDOW_GROUP, b)
            if (b < self.worker.sinks or b >= held_from) and (WINDOW_GROUP, b) not in self.masked
            else BAD_PAGE_INDEX
            for b in range(blocks)
        ]
        full = [self.page(FA_GROUP, b) for b in range(blocks)]
        return [window, full]

    def data(self) -> RequestData:
        """Set the request up for its next chunk; the RequestData that pass lists."""
        size = min(self.chunk, len(self.tokens) - self.position)
        request = self.request
        request.context_current_position = self.position
        request.context_chunk_size = size
        request.is_last_context_chunk = self.position + size >= len(self.tokens)
        return RequestData(
            request_id=request.request_id,
            new_tokens=list(self.tokens) if self.first else [],
            new_block_ids=[],
            computed_position=self.position,
            num_scheduled_tokens=size,
            current_block_ids_by_layer_group=self.pages(self.position, self.position + size),
        )

    def advance(self) -> None:
        self.position += self.request.context_chunk_size
        self.first = False


def build(scheduler, *prefills):
    """One pass's metadata for `prefills` (not yet advanced)."""
    output = SchedulerOutput()
    for prefill in prefills:
        (output.new_requests if prefill.first else output.cached_requests).append(prefill.data())
    return scheduler.build_connector_meta(output)


def step(scheduler, *prefills):
    """One pass that runs: its metadata, its saves confirmed, every prefill advanced."""
    metadata = build(scheduler, *prefills)
    scheduler.confirm_forwarded_saves()
    for prefill in prefills:
        prefill.advance()
    return metadata


def run(scheduler, prefill):
    """Every pass of `prefill`'s prompt."""
    passes = []
    while not prefill.done:
        passes.append(step(scheduler, prefill))
    return passes


def look_up(scheduler, prefill, hit: PrefixHit, local_tokens: int = 0):
    scheduler._worker.hit = hit
    return scheduler.get_num_new_matched_tokens(prefill.request, local_tokens)


def window_miss(point=P) -> PrefixHit:
    return PrefixHit(0, outcome="window_miss", fa_end=point, end_window=(0, 4))


def snapshot_entries(passes):
    """Per pass, the entries listed after the requests' own (one per request at most): the fork snapshots."""
    out = []
    for metadata in passes:
        seen, extra = set(), []
        for entry in metadata.saves:
            if entry.request_id in seen:
                extra.append(entry)
            seen.add(entry.request_id)
        out.append(extra)
    return out


def keyed(pages):
    return [(page.layer_group_id, bytes(page.block_hash)) for page in pages]


class Recorder:
    """Stands in for the module logger."""

    def __init__(self):
        self.lines = []

    def info(self, message, *args, **kwargs):
        self.lines.append(("info", message))

    def warning(self, message, *args, **kwargs):
        self.lines.append(("warning", message))

    def error(self, message, *args, **kwargs):
        self.lines.append(("error", message))


class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


# ---- fixtures ----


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
    return path


@pytest.fixture
def fork_env(monkeypatch, store_config):
    """Copy-on-save, fork snapshots on with test-sized thresholds, the evictor configured; nothing else."""
    for name in (
        ENDPOINT_GC_ENV,
        ENDPOINT_GC_EXACT_ENV,
        WINDOW_REWIND_TAIL_ENV,
        WINDOW_REWIND_TAIL_TOKENS_ENV,
        LOOKUP_CACHE_ENV,
        SAVE_DEDUPE_ENV,
        REBASE_DETECT_ENV,
        RESAVE_MIN_TOKENS_ENV,
        FORK_SNAPSHOT_PER_MIN_ENV,
        FORK_SNAPSHOT_SKIP_EXISTING_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(COPY_ON_SAVE_ENV, "1")
    monkeypatch.setenv(FORK_SNAPSHOT_ENV, "1")
    monkeypatch.setenv(EVICTOR_ENV, "127.0.0.1:1")
    monkeypatch.setenv(FORK_SNAPSHOT_MIN_TOKENS_ENV, str(2 * TPB))
    monkeypatch.setenv(FORK_SNAPSHOT_MIN_GAIN_ENV, str(TPB))
    return monkeypatch


def make_scheduler(worker, *, rewind_tokens=0):
    llm_args = SimpleNamespace(
        model="/models/test-model",
        kv_cache_config=SimpleNamespace(
            tokens_per_block=TPB,
            block_reuse_config=SimpleNamespace(swa_endpoint_rewind_tokens=rewind_tokens),
        ),
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        context_parallel_size=1,
        sparse_attention_config=None,
        kv_connector_config=SimpleNamespace(
            connector="mooncake-store",
            mooncake_store=SimpleNamespace(run_dir=None),
        ),
    )
    scheduler = MooncakeStoreConnectorScheduler(llm_args)
    scheduler._worker = worker
    return scheduler


def forked_request(scheduler, worker, request_id=1, *, blocks=24, chunk=16, point=P):
    """A request of `blocks` blocks whose lookup misses the window at its full-attention end `point`."""
    prefill = Prefill(worker, request_id, prompt(request_id, blocks), chunk)
    assert look_up(scheduler, prefill, window_miss(point)) == (0, False)
    return prefill


# ---- flag off ----


def test_flag_off_lists_exactly_what_it_listed_before(fork_env):
    """Off, nothing is built and no entry changes; on, each request's own entries are untouched and the snapshot is one
    more entry, after them."""

    def passes(on: bool):
        if on:
            fork_env.setenv(FORK_SNAPSHOT_ENV, "1")
        else:
            fork_env.delenv(FORK_SNAPSHOT_ENV)
        worker = FakeWindowWorker()
        scheduler = make_scheduler(worker)
        assert (scheduler._fork is not None) == on
        return run(scheduler, forked_request(scheduler, worker))

    def own(metadata):
        entry = metadata.saves[0]
        endpoint = entry.endpoint
        return (
            [(p.layer_group_id, bytes(p.block_hash), p.page_index) for p in entry.pages],
            entry.end_block,
            entry.end_hash,
            None
            if endpoint is None
            else (
                endpoint.end_block,
                endpoint.resume_block,
                endpoint.unit_blocks,
                endpoint.gc_end,
                endpoint.fork,
            ),
        )

    off, on = passes(False), passes(True)
    assert len(off) == len(on) == 6
    assert all(len(metadata.saves) == 1 for metadata in off)
    assert all(entry.branch is None for metadata in off for entry in metadata.saves)
    assert [own(metadata) for metadata in off] == [own(metadata) for metadata in on]
    assert [len(metadata.saves) for metadata in on] == [1, 1, 2, 1, 1, 1]
    # The prompt end's evictor message is what it was: no fork key.
    header = json.loads(publish(FakeWindowWorker(), off[-1].saves[0].endpoint)[1])
    assert "fork" not in header


def test_flag_on_takes_nothing_where_the_lookup_found_the_window(fork_env):
    worker = FakeWindowWorker()
    scheduler = make_scheduler(worker)
    prefill = Prefill(worker, 1, prompt(1, 24), 16)
    look_up(scheduler, prefill, PrefixHit(0, outcome="fa_miss", fa_end=0))
    assert all(len(metadata.saves) == 1 for metadata in run(scheduler, prefill))
    assert scheduler._requests[1].fork.status == "none"
    assert scheduler._fork.stats["eligible"] == 0


def test_flag_is_refused_without_copy_on_save(fork_env):
    fork_env.delenv(COPY_ON_SAVE_ENV)
    recorder = Recorder()
    fork_env.setattr(fork_snapshot_module, "logger", recorder)
    assert make_scheduler(FakeWindowWorker())._fork is None
    assert any(level == "warning" and "copy-on-save" in line for level, line in recorder.lines)


# ---- the snapshot is a prompt end's window ----


class FakeSocket:
    def __init__(self):
        self.sent = []

    def send_multipart(self, frames, flags=0):
        self.sent.append(list(frames))


def publish(worker, endpoint, clean=True):
    """The frames EndpointPublisher sends for `endpoint` (no ZMQ: a recording socket)."""
    publisher = object.__new__(EndpointPublisher)
    publisher._worker = worker
    publisher._lock = threading.Lock()
    publisher._socket = FakeSocket()
    publisher._again = type("Again", (Exception,), {})
    publisher._noblock = 0
    publisher.sent = publisher.dropped = 0
    publisher.busy_s = publisher.max_call_s = 0.0
    publisher._next_report = float("inf")
    publisher(endpoint, clean)
    (frames,) = publisher._socket.sent
    return frames


@pytest.mark.parametrize("sinks", [0, 1], ids=["no_sinks", "one_sink_block"])
@pytest.mark.parametrize("tail", [False, True], ids=["no_tail", "rewind_tail"])
def test_snapshot_lists_what_a_prompt_ending_there_lists(fork_env, tail, sinks):
    """Request A forks at P inside its prompt; request B's prompt is A's first P blocks. A's snapshot carries the same
    keys in the same order as B's prompt-end window, and its evictor unit is B's end unit (minus B's rewind tail):
    same end, same chain, same unit pages and commit page."""
    if tail:
        fork_env.setenv(WINDOW_REWIND_TAIL_ENV, "1")
        fork_env.setenv(WINDOW_REWIND_TAIL_TOKENS_ENV, str(2 * TPB))
    worker = FakeWindowWorker(sinks=sinks)
    scheduler = make_scheduler(worker, rewind_tokens=4 * TPB if tail else 0)
    sink_blocks = list(range(sinks))
    # The window at P: the sinks and [stale_from(P), P) = blocks 6..9; B's rewind tail adds blocks 4, 5.
    window = sink_blocks + [6, 7, 8, 9]
    tail_blocks = [4, 5] if tail else []

    a = forked_request(scheduler, worker, 1)
    a_passes = run(scheduler, a)
    (snapshot,) = [entry for extra in snapshot_entries(a_passes) for entry in extra]

    b = Prefill(worker, 2, SHARED, 16)
    look_up(scheduler, b, PrefixHit(0, outcome="fa_miss", fa_end=0))
    b_passes = run(scheduler, b)
    b_end = b_passes[-1].saves[0]
    assert b_end.end_block == P
    b_window = [page for page in b_end.pages if page.layer_group_id == WINDOW_GROUP]

    # Same keys (layer group, chain hash), same order.
    assert keyed(snapshot.pages) == keyed(b_window)
    assert keyed(snapshot.pages) == [
        (WINDOW_GROUP, bytes(chain_of(SHARED).hashes[b])) for b in window
    ]
    # Addressed with the pages A's pass ran on.
    assert [page.page_index for page in snapshot.pages] == [a.page(WINDOW_GROUP, b) for b in window]

    fork_ref, end_ref = snapshot.branch, b_end.endpoint
    assert fork_ref.fork and not end_ref.fork
    assert (fork_ref.end_block, fork_ref.resume_block, fork_ref.gc_end) == (end_ref.end_block, 0, 0)
    assert list(fork_ref.chain.hashes[:P]) == list(end_ref.chain.hashes[:P])
    assert (
        fork_ref.unit_blocks
        == scheduler.endpoint_unit_blocks(P, tail_blocks=0)
        == {WINDOW_GROUP: window}
    )
    # B's end also stores its rewind tail (saved by earlier passes); the snapshot does not.
    assert end_ref.unit_blocks == {WINDOW_GROUP: sink_blocks + tail_blocks + [6, 7, 8, 9]}

    # What the evictor receives: the same message but for the fork mark (and the rewind tail, when on).
    fork_frames, end_frames = publish(worker, fork_ref), publish(worker, end_ref)
    fork_header, end_header = json.loads(fork_frames[1]), json.loads(end_frames[1])
    assert fork_header.pop("fork") is True
    assert fork_header["commit"] == {"0": P - 1}
    if tail:
        # The end's commit page is the last block every resume point of its unit reads (P - T - 1).
        assert (end_header.pop("unit"), end_header.pop("commit")) == (
            {"0": sink_blocks + tail_blocks + [6, 7, 8, 9]},
            {"0": 7},
        )
        assert (fork_header.pop("unit"), fork_header.pop("commit")) == ({"0": window}, {"0": P - 1})
    assert fork_header == end_header
    assert fork_frames[2] == end_frames[2] == b"".join(chain_of(SHARED).hashes[:P])


# ---- timing: the pass whose chunk holds P ----


@pytest.mark.parametrize(
    "chunk, point, listing_pass",
    [
        (16, 10, 2),  # P = 40 tokens inside the third chunk [32, 48)
        # P = 32 tokens ends the second chunk [16, 32): the pass starting at P lists it, holding exactly its window.
        (16, 8, 2),
        (12, 10, 3),  # chunks of three blocks: [36, 48) crosses P mid-chunk
        (64, 10, 0),  # one chunk [0, 64) computes P
    ],
)
def test_snapshot_is_listed_by_the_pass_whose_chunk_holds_the_fork_point(
    fork_env, chunk, point, listing_pass
):
    worker = FakeWindowWorker()
    scheduler = make_scheduler(worker)
    prefill = forked_request(scheduler, worker, chunk=chunk, point=point)
    passes = run(scheduler, prefill)
    extras = snapshot_entries(passes)
    assert [len(extra) for extra in extras] == [
        1 if i == listing_pass else 0 for i in range(len(passes))
    ]
    (snapshot,) = extras[listing_pass]
    _, window_from = worker.stale_blocks(WINDOW_GROUP, point * TPB)
    assert [page.page_index for page in snapshot.pages] == [
        prefill.page(WINDOW_GROUP, b) for b in range(window_from, point)
    ]
    # Every token below P is computed before the pass ends, and it holds every window page at P from its chunk start.
    chunk_start = listing_pass * chunk
    assert chunk_start <= point * TPB < chunk_start + chunk
    assert worker.stale_blocks(WINDOW_GROUP, chunk_start)[1] <= window_from
    assert scheduler._requests[1].fork.status == "listed"


def test_snapshot_skips_a_window_page_the_request_does_not_hold(fork_env):
    worker = FakeWindowWorker()
    scheduler = make_scheduler(worker)
    prefill = forked_request(scheduler, worker)
    prefill.masked.add((WINDOW_GROUP, 7))
    passes = run(scheduler, prefill)
    assert not any(snapshot_entries(passes))
    assert scheduler._requests[1].fork.status == "unheld"
    assert scheduler._fork.stats["unheld"] == 1


def test_vetoed_pass_lists_the_snapshot_again(fork_env):
    """A pass vetoed after its metadata was built (attention DP) never copied the snapshot: its save progress, the
    snapshot plan with it, is restored and the pass that runs the chunk lists it."""
    worker = FakeWindowWorker()
    scheduler = make_scheduler(worker)
    prefill = forked_request(scheduler, worker)
    step(scheduler, prefill)
    step(scheduler, prefill)
    vetoed = build(scheduler, prefill)
    assert len(vetoed.saves) == 2
    assert scheduler._requests[1].fork.status == "listed"
    scheduler.revert_unforwarded_saves()
    assert scheduler._requests[1].fork.status == "pending"
    again = step(scheduler, prefill)
    assert len(again.saves) == 2
    assert keyed(again.saves[1].pages) == keyed(vetoed.saves[1].pages)


def test_snapshot_leaves_out_pages_its_own_entry_lists(fork_env):
    """P just below the prompt's own end and rewind tail, all in one chunk: the window and tail pages the request's
    own entry lists are not listed twice in the pass, while the snapshot's unit still names them."""
    fork_env.setenv(WINDOW_REWIND_TAIL_ENV, "1")
    fork_env.setenv(WINDOW_REWIND_TAIL_TOKENS_ENV, str(2 * TPB))
    worker = FakeWindowWorker()
    scheduler = make_scheduler(worker, rewind_tokens=4 * TPB)
    # E = 16, T = 2: the end's unit is [10, 16); P = 13 reads [9, 13).
    prefill = forked_request(scheduler, worker, blocks=16, chunk=64, point=13)
    (metadata,) = run(scheduler, prefill)
    own, snapshot = metadata.saves
    own_window = [
        b for b in range(16) if (WINDOW_GROUP, bytes(prefill_hash(prefill, b))) in keyed(own.pages)
    ]
    assert own_window == [10, 11, 12, 13, 14, 15]
    assert keyed(snapshot.pages) == [(WINDOW_GROUP, bytes(prefill_hash(prefill, 9)))]
    assert not set(keyed(own.pages)) & set(keyed(snapshot.pages))
    assert snapshot.branch.unit_blocks == {WINDOW_GROUP: [9, 10, 11, 12]}


def prefill_hash(prefill, block):
    return chain_of(prefill.tokens).hashes[block]


# ---- who takes one ----


@pytest.mark.parametrize(
    "min_tokens, hit, blocks, local, status",
    [
        (11 * TPB, window_miss(), 24, 0, "shallow"),  # P = 40 tokens < 44
        (10 * TPB, window_miss(), 24, 0, "listed"),  # P = 40 tokens, exactly the minimum
        (2 * TPB, window_miss(), 11, 0, "listed"),  # P = 10 below the prompt end 11 (no tail)
        # A rewound hit resumed at block 9: one block below P is less than the minimum gain of two.
        (2 * TPB, PrefixHit(9, {0: 5}, outcome="rewound", fa_end=P), 24, 0, "no_gain"),
        (2 * TPB, PrefixHit(0, outcome="probe_failed", fa_end=P), 24, 0, "none"),
        (2 * TPB, PrefixHit(10, {0: 6}, outcome="full", fa_end=P), 24, 0, "none"),
    ],
)
def test_who_takes_a_snapshot(fork_env, min_tokens, hit, blocks, local, status):
    fork_env.setenv(FORK_SNAPSHOT_MIN_TOKENS_ENV, str(min_tokens))
    fork_env.setenv(FORK_SNAPSHOT_MIN_GAIN_ENV, str(2 * TPB))
    worker = FakeWindowWorker()
    scheduler = make_scheduler(worker)
    prefill = Prefill(worker, 1, prompt(1, blocks), 16)
    matched, _ = look_up(scheduler, prefill, hit, local)
    prefill.position = matched
    passes = run(scheduler, prefill)
    assert scheduler._requests[1].fork.status == status
    assert sum(len(extra) for extra in snapshot_entries(passes)) == (status == "listed")


def test_the_prompt_end_and_its_tail_cover_a_fork_just_below_it(fork_env):
    fork_env.setenv(WINDOW_REWIND_TAIL_ENV, "1")
    fork_env.setenv(WINDOW_REWIND_TAIL_TOKENS_ENV, str(2 * TPB))
    worker = FakeWindowWorker()
    scheduler = make_scheduler(worker, rewind_tokens=4 * TPB)
    # E = 12, T = 2: the end's unit holds the window of every resume point in [10, 12], P = 10 among them.
    prefill = forked_request(scheduler, worker, blocks=12)
    assert not any(snapshot_entries(run(scheduler, prefill)))
    assert scheduler._requests[1].fork.status == "covered"


def test_rate_limit_per_rank_and_minute(fork_env):
    fork_env.setenv(FORK_SNAPSHOT_PER_MIN_ENV, "1")
    worker = FakeWindowWorker()
    scheduler = make_scheduler(worker)
    clock = Clock()
    scheduler._fork._clock = clock
    # Three requests forking at different points (their own content below P), all in one chunk.
    shared = {rid: [rid * 7_000 + i for i in range(40)] for rid in (1, 2, 3)}
    prefills = {}
    for rid in (1, 2):
        prefills[rid] = Prefill(worker, rid, prompt(rid, 16, shared[rid]), 64)
        look_up(scheduler, prefills[rid], window_miss())
    metadata = step(scheduler, prefills[1], prefills[2])
    assert [entry.request_id for entry in metadata.saves] == [1, 2, 1]
    assert scheduler._requests[2].fork.status == "rate_limited"
    clock.now += 61.0
    prefills[3] = Prefill(worker, 3, prompt(3, 16, shared[3]), 64)
    look_up(scheduler, prefills[3], window_miss())
    metadata = step(scheduler, prefills[3])
    assert [entry.request_id for entry in metadata.saves] == [3, 3]
    assert scheduler._fork.stats["listed"] == 2 and scheduler._fork.stats["rate_limited"] == 1


@pytest.mark.parametrize(
    "stored_blocks, skip_existing, listed",
    [
        (range(6, 10), "1", False),  # the store holds the whole window at P
        (range(6, 9), "1", True),  # all but the commit page: taken (the put skips what is stored)
        (range(6, 10), "0", True),  # knob off: not probed, taken
    ],
)
def test_a_window_the_store_holds_is_not_taken_again(
    fork_env, stored_blocks, skip_existing, listed
):
    fork_env.setenv(FORK_SNAPSHOT_SKIP_EXISTING_ENV, skip_existing)
    worker = FakeWindowWorker()
    scheduler = make_scheduler(worker)
    hashes = chain_of(SHARED).hashes
    worker.stored = {(WINDOW_GROUP, bytes(hashes[b])) for b in stored_blocks}
    prefill = forked_request(scheduler, worker)
    passes = run(scheduler, prefill)
    assert sum(len(extra) for extra in snapshot_entries(passes)) == listed
    assert scheduler._requests[1].fork.status == ("listed" if listed else "existing")
    assert worker.window_probes == ([] if skip_existing == "0" else [{WINDOW_GROUP: [6, 7, 8, 9]}])


def test_a_sibling_forking_at_the_same_point_in_the_same_pass_is_not_listed_twice(fork_env):
    worker = FakeWindowWorker()
    scheduler = make_scheduler(worker)
    first, second = (Prefill(worker, rid, prompt(rid, 16), 64) for rid in (1, 2))
    for prefill in (first, second):
        look_up(scheduler, prefill, window_miss())
    metadata = step(scheduler, first, second)
    assert [entry.request_id for entry in metadata.saves] == [1, 2, 1]
    assert scheduler._requests[2].fork.status == "existing"


# ---- after: hits, the report line, the endpoint GC ----


def test_hits_and_the_report_line(fork_env):
    recorder = Recorder()
    fork_env.setattr(fork_snapshot_module, "logger", recorder)
    worker = FakeWindowWorker()
    scheduler = make_scheduler(worker)
    clock = Clock()
    scheduler._fork._clock = clock
    scheduler._fork._reported_at = clock.now
    run(scheduler, forked_request(scheduler, worker, 1))
    assert any("ledger fork:" in line and f"end_block={P}" in line for _, line in recorder.lines)

    # A sibling resumes at P from the store (full hit, window run from block 6).
    clock.now += 61.0
    sibling = Prefill(worker, 2, prompt(2, 20), 16)
    assert look_up(
        scheduler, sibling, PrefixHit(P, {WINDOW_GROUP: 6}, outcome="full", fa_end=P)
    ) == (P * TPB, False)
    sibling.position = P * TPB
    run(scheduler, sibling)
    assert scheduler._fork.stats["hits"] == 1 and scheduler._fork.stats["hit_tokens"] == P * TPB
    (report,) = [line for _, line in recorder.lines if "fork snapshots, last" in line]
    assert "listed 1 (4 pages, 0.00 GiB) of 1 window misses" in report
    assert f"hits on this rank's snapshots 1 ({P * TPB} tokens)" in report
    assert scheduler._fork.stats["bytes"] == 4 * WINDOW_PAGE_BYTES


@pytest.mark.parametrize(
    "tail, present_from, kept",
    [
        (True, 6, True),  # the snapshot: window only, the unit [4, 10) is not whole -> kept
        (True, 4, False),  # a prompt end at P with its rewind tail: whole -> retired
        (
            False,
            6,
            False,
        ),  # no tail: the snapshot reads as a whole end -> retired (warned at start)
    ],
)
def test_the_exact_endpoint_gc_keeps_a_snapshot_a_request_resumed_from(
    fork_env, tail, present_from, kept
):
    fork_env.setenv(ENDPOINT_GC_ENV, "1")
    fork_env.setenv(ENDPOINT_GC_EXACT_ENV, "1")
    if tail:
        fork_env.setenv(WINDOW_REWIND_TAIL_ENV, "1")
        fork_env.setenv(WINDOW_REWIND_TAIL_TOKENS_ENV, str(2 * TPB))
    recorder = Recorder()
    fork_env.setattr(fork_snapshot_module, "logger", recorder)
    worker = FakeWindowWorker()
    scheduler = make_scheduler(worker, rewind_tokens=4 * TPB)
    warned = any(
        level == "warning" and "endpoint GC removes" in line for level, line in recorder.lines
    )
    assert warned == (not tail)

    resumed = Prefill(worker, 2, prompt(2, 20), 16)
    hit = PrefixHit(P, {WINDOW_GROUP: present_from}, outcome="full", fa_end=P)
    assert look_up(scheduler, resumed, hit) == (P * TPB, False)
    resumed.position = P * TPB
    passes = run(scheduler, resumed)
    removals = [removal for metadata in passes for removal in metadata.window_removals]
    stats = scheduler.gc_exact_stats
    if kept:
        assert removals == [] and stats["kept_lookup"] == 1
        assert passes[-1].saves[0].endpoint.gc_end == 0
    else:
        unit_from = 4 if tail else 6
        hashes = chain_of(resumed.tokens).hashes
        assert [(r.layer_group_id, bytes(r.block_hash)) for r in removals] == [
            (WINDOW_GROUP, bytes(hashes[b])) for b in range(unit_from, P)
        ]
        assert stats["retired_lookup"] == 1


# ---- evictor and worker ----


def fork_header(hashes, end, unit, *, fork):
    frames = endpoint_message(
        end_block=end,
        resume_block=0,
        hashes=hashes,
        unit_blocks={WINDOW_GROUP: unit},
        commit={WINDOW_GROUP: end - 1},
        namespaces={WINDOW_GROUP: "ns/lg0", FA_GROUP: "ns/lg1"},
        bytes_per_page={WINDOW_GROUP: WINDOW_PAGE_BYTES, FA_GROUP: FA_PAGE_BYTES},
        window_groups=(WINDOW_GROUP,),
        tokens_per_block=TPB,
        clean=True,
        gc_end=0,
        rank=0,
        fork=fork,
    )
    return json.loads(frames[1]), frames[2]


def test_evictor_indexes_a_snapshot_as_an_lru_unit_never_demoted_as_small():
    clock = Clock()
    evictor = PoolEvictor(
        lambda keys: [0] * len(keys),
        lambda: (0, 1),
        clock=clock,
        demote_small_tokens=64,
        demote_small_s=300.0,
    )
    index = evictor.index
    hashes = chain_of(prompt(1, 24)).hashes
    snapshot = index.add(*fork_header(hashes, P, [6, 7, 8, 9], fork=True))
    # 40 tokens is under the 64-token demotion threshold: a prompt end there would be ordered 300 s older.
    assert snapshot.fork and not index.is_small(snapshot) and snapshot.priority == clock.now
    other = index.add(
        *fork_header(chain_of(prompt(2, 24, [5] * 40)).hashes, P, [6, 7, 8, 9], fork=False)
    )
    assert index.is_small(other) and other.priority == clock.now - 300.0
    assert "fork_units=1 fork_added=1" in evictor.index_report(0, 1)

    # The request's own end later on the same path re-ages the snapshot (whole-conversation LRU) ...
    clock.now += 10.0
    version = snapshot.version
    end = index.add(*fork_header(hashes, 24, [20, 21, 22, 23], fork=False))
    assert snapshot.version > version and snapshot.priority == clock.now
    # ... and while both are retained, evicting the snapshot frees its window pages only (the FA prefix is shared),
    removal = index.removal(snapshot)
    assert removal.commit_keys == [f"ns/lg0/{hashes[P - 1].hex()}"]
    assert sorted(removal.rest_keys) == sorted(f"ns/lg0/{hashes[b].hex()}" for b in (6, 7, 8))
    # ... while evicting the end leaves the snapshot its full-attention prefix.
    fa_keys = [key for key in index.removal(end).rest_keys if key.startswith("ns/lg1/")]
    assert sorted(fa_keys) == sorted(f"ns/lg1/{hashes[b].hex()}" for b in range(P, 24))

    # A prompt end at the snapshot's point takes its place, rewind tail included.
    replaced = index.add(*fork_header(hashes, P, [4, 5, 6, 7, 8, 9], fork=False))
    assert index.units[replaced.uid] is replaced and not replaced.fork
    assert (WINDOW_GROUP, 4) in replaced.pages and index.fork_retained == 0


def test_worker_publishes_a_snapshot_when_its_save_item_is_done():
    published = []
    fake = SimpleNamespace(
        _save_lock=threading.Lock(),
        _endpoint_unclean=set(),
        _outstanding_saves={7: 2, 8: 1},
        _endpoints_waiting={},
        _publish_endpoint=lambda endpoint, clean: published.append((endpoint, clean)),
    )
    page = PageTransfer(b"\x01" * 16, WINDOW_GROUP, 3)
    end_ref = EndpointRef(24, 0, None, {WINDOW_GROUP: [20, 21, 22, 23]})
    fork_ref = EndpointRef(P, 0, None, {WINDOW_GROUP: [6, 7, 8, 9]}, fork=True)
    item = [
        RequestTransfers(7, [page], endpoint=end_ref),
        RequestTransfers(8, [page]),
        RequestTransfers(7, [page], branch=fork_ref),
    ]
    MooncakeStoreConnectorWorker._retire_save_item(fake, item, True, 3, 0)
    # The snapshot first (its item is done), then the request's end (its last save is done).
    assert published == [(fork_ref, True), (end_ref, True)]

    # An item that did not store every page publishes its snapshot unclean (evicted first).
    published.clear()
    fake._outstanding_saves = {9: 1}
    MooncakeStoreConnectorWorker._retire_save_item(
        fake, [RequestTransfers(9, [page, page], branch=fork_ref)], True, 1, 0
    )
    assert published == [(fork_ref, False)]


def test_snapshot_settings_from_the_environment(fork_env):
    fork_env.setenv(FORK_SNAPSHOT_MIN_TOKENS_ENV, "4096")
    fork_env.setenv(FORK_SNAPSHOT_MIN_GAIN_ENV, "0")
    fork_env.setenv(FORK_SNAPSHOT_PER_MIN_ENV, "0")
    fork_env.setenv(FORK_SNAPSHOT_SKIP_EXISTING_ENV, "0")
    snapshots = make_scheduler(FakeWindowWorker())._fork
    assert isinstance(snapshots, ForkSnapshots)
    assert (
        snapshots.min_tokens,
        snapshots.min_gain_tokens,
        snapshots.per_minute,
        snapshots.skip_existing,
    ) == (
        4096,
        1,
        0,
        False,
    )


def test_snapshot_default_depth_is_16k_tokens(fork_env):
    fork_env.delenv(FORK_SNAPSHOT_MIN_TOKENS_ENV)
    assert make_scheduler(FakeWindowWorker())._fork.min_tokens == 16384
