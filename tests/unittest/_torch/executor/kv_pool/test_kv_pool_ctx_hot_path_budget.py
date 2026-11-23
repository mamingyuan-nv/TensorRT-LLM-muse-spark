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
"""The context side's hot-path hooks on the executor thread, at production chain lengths, on CPU: one request of 1k
and of 4k blocks through the real connector leader (scheduler.py, pool mode) and the real CtxPool (ctx_side.py) over
the real in-process directory (ctx_fakes.World, arena segments as large as a production pass needs) -- the gate, the
reservation, each pass's metadata and copy-on-save (the full-attention pages into the signing ring, the window
snapshot), the hand-off, or the release before one.

The budget, per request, counted rather than only timed (deterministic: one thread, the world's clock):
  ops         every bytecode the executor-thread hooks run and every C function they call (sys.monitoring's
              INSTRUCTION and CALL events, on the hooks' thread): at most OPS_PER_BLOCK per block, every block's
              hash in the gate seen by the count; a 4k-block request at most LINEAR_SLACK x 4 times a
              1k-block one, and its costliest pass at most LINEAR_SLACK times the 1k one's (a pass is CHUNK_BLOCKS
              blocks either way: O(blocks) a request, never O(blocks) a pass)
  messages    what the rank sends the directory for the request: at most MESSAGES_PER_REQUEST, whatever its length
  mover       sign tasks posted to the mover: at most MOVER_POSTS_PER_PASS a pass (one per contiguous block range)
  events      the save copier's CUDA events (remote.CudaEvents over FakeCudart): created only for the batches of one
              pass in flight, never destroyed while serving, DisableTiming without BlockingSync
  copies      one copier submit a pass, all on the save copier's own stream, at most two copies per page region
              (its ring range; under copy, its FA write too), its batches cut every batch_pages pages, and no wait for
              a copy on the executor thread (ctx_side never imports CUDA: no .item(), .cpu() or synchronize of its
              own; its only host syncs are the copier's event waits, counted here)
  time        the pool's own hook timers (CtxPool.hook_ms): HOOK_BUDGET_MS per constant-size hook and per pass, with
              WALL_SLACK for a loaded CPU
Each regression the 11-22 stall was suspected of -- a directory message per block, a synchronous copy per page, an
index rebuilt per block, a busy-poll per page -- is put back in turn and must break the budget. The whole budget holds
with M4 load-is-move on (TRTLLM_KV_POOL_LOAD_IS_MOVE) as off; and a continuing request's `moved` -- one a bind, on the
scheduler's admission note or its first pass -- adds at most M4_OPS_EXTRA operations to either hook, whether its load
moved M4_SIZES' 256 or 1k blocks (O(1): what a bind moves is counted on the directory thread; the stored chain lands in
real arena grains, half a MiB a page here, so the sizes stay below the others'). The request timeline
(TRTLLM_KV_POOL_REQ_TIMELINE) adds at most TIMELINE_OPS_EXTRA operations to a request's gate, reservation, hand-off
or release and TIMELINE_PASS_EXTRA to a pass, the same at 1k and 4k blocks; its lines are never written on the
executor thread.

`profile_request` is the same request under cProfile (a stall's first suspect list)."""

__extra_import_path__ = ["."]

import cProfile
import ctypes
import gc
import io
import math
import pstats
import sys
import threading
import time
from collections import defaultdict
from types import SimpleNamespace

import pytest

xxhash = pytest.importorskip("xxhash")
import ctx_fakes  # noqa: E402
from ctx_fakes import FA, TPB, WIN, WINDOW_BLOCKS, World, chain, page_data, request_transfers  # noqa: E402
from dataplane_fakes import FakeCudart, load_kv_pool  # noqa: E402

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import RequestData, SchedulerOutput  # noqa: E402
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.scheduler import (  # noqa: E402
    MooncakeStoreConnectorScheduler,
)
from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side as kc  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import remote as kr  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool.protocol import GRAIN_BYTES, Grains  # noqa: E402
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState  # noqa: E402

BAD = -1
CHUNK_BLOCKS = 256  # one 8192-token chunk of the production layout (32 tokens a block)
BIG_SEG = 160 << 20  # arena segments of 320 grains: a pass's ring and check area fit one, as on a production arena
OPS_PER_BLOCK = 1200  # bytecodes and C calls a block, every hook of the request together (measured 11-22: see the test)
#: The gate hashes the chain (BlockHashChain.extend: keys._digest once a block, on the executor thread); the count
#: must have seen every one of those calls, or it missed the chain's hashing. sys.settrace's opcode events, this
#: test's counter before, were not exact -- a loop's bytecodes were reported only some time into it, differently on
#: 3.12 and 3.14 (job 2155687, Python 3.12: the first 1k gate of the process counted 4,514 ops, every later one
#: 63,312; a standalone loop of 100 hashes counted 201 ops on 3.14, 2,124 under sys.monitoring on both)
#: sys.monitoring's tool id for the count (not the debugger's, coverage's, profiler's -- cProfile's -- or optimizer's)
OPS_TOOL = 4
LINEAR_SLACK = 1.25
MESSAGES_PER_REQUEST = 4  # lookup, bind, hand-off (or lost): measured 3
MOVER_POSTS_PER_PASS = 2  # the pass's full-attention range, the window snapshot in the last
HOOK_BUDGET_MS = 2.0  # per constant-size hook call, and per pass of CHUNK_BLOCKS blocks (measured ~2 ms a pass)
WALL_SLACK = 4.0  # a shared or slower CPU: the counts above are the strict part of the budget
EXECUTOR_HOOKS = ("gate", "reserve", "pass", "handoff", "release")
M4_OPS_EXTRA = 400  # operations M4's `moved` adds to the admission note or a pass at most, whatever the blocks moved
M4_SIZES = (256, 1024)
#: The request timeline (TRTLLM_KV_POOL_REQ_TIMELINE): operations it adds to one request's gate, reservation,
#: hand-off or release at most, and to one pass -- a few times and counts noted, its line queued for the directory
#: thread (measured 11-22: see the test)
TIMELINE_OPS_EXTRA = 300
TIMELINE_PASS_EXTRA = 150
#: Increment 2's tree sample (ctx_side.CtxPool.after_launch): operations a gap after a launch costs the executor thread
#: at most -- outside a window (one clock read) and inside one (one chain's walk, the C++ call stood in for, and the
#: window's last queueing its question for the directory thread), whatever the chains' lengths (measured 11-22)
DUP_IDLE_OPS = 80  # (exact counts, 11-23: 54; settrace had counted under 40)
DUP_GAP_OPS = 400


class Ops:
    """The executor-thread hooks of one request, by name: their operations (`count`: every bytecode they run and every
    C function they call, on the calling thread -- sys.monitoring's INSTRUCTION events and its CALL events of
    callables without bytecode, exact from the first instruction on every Python version that has it; sys.settrace
    / sys.setprofile before 3.12) or their wall time; `active` while one runs (the copier's waits count only then)."""

    def __init__(self, count: bool = False):
        self.count = bool(count)
        self.ops = defaultdict(int)
        self.wall = defaultdict(float)
        self.calls = defaultdict(list)  # name -> each call's wall time (s)
        self.hashed = 0  # keys._digest calls counted (the chain's hashing: one a block)
        self.passes = 0
        self.pass_ops = []  # each pass's operations
        self.pass_wall_max = 0.0
        self.copy_waits = 0
        self.active = False
        self._n = 0

    def _frame(self, frame, event, arg):
        frame.f_trace_opcodes = True
        return self._opcode

    def _opcode(self, frame, event, arg):
        if event == "opcode":
            self._n += 1
        return self._opcode

    def _c_call(self, frame, event, arg):
        if event == "c_call":
            self._n += 1

    def _start(self) -> None:
        mon = getattr(sys, "monitoring", None)
        if mon is None:
            sys.settrace(self._frame)
            sys.setprofile(self._c_call)
            return
        me = threading.get_ident()
        from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.keys import _digest

        def instruction(code, offset):
            if threading.get_ident() == me:
                self._n += 1

        def call(code, offset, callable_, arg0):
            if threading.get_ident() != me:
                return
            if callable_ is _digest:
                self.hashed += 1
            if not hasattr(callable_, "__code__"):
                self._n += 1  # a C function (a Python one's bytecodes count as instructions)

        if mon.get_tool(OPS_TOOL) is None:
            mon.use_tool_id(OPS_TOOL, "kv_pool hot-path ops")
        mon.register_callback(OPS_TOOL, mon.events.INSTRUCTION, instruction)
        mon.register_callback(OPS_TOOL, mon.events.CALL, call)
        mon.set_events(OPS_TOOL, mon.events.INSTRUCTION | mon.events.CALL)

    @staticmethod
    def _stop() -> None:
        mon = getattr(sys, "monitoring", None)
        if mon is None:
            sys.setprofile(None)
            sys.settrace(None)
            return
        mon.set_events(OPS_TOOL, 0)
        mon.register_callback(OPS_TOOL, mon.events.INSTRUCTION, None)
        mon.register_callback(OPS_TOOL, mon.events.CALL, None)

    def run(self, name, fn, *args, **kwargs):
        self._n = 0
        self.active = True
        started = time.perf_counter()
        if self.count:
            self._start()
        try:
            return fn(*args, **kwargs)
        finally:
            if self.count:
                self._stop()
            took = time.perf_counter() - started
            self.wall[name] += took
            self.calls[name].append(took)
            self.active = False
            self.ops[name] += self._n


class PoolWorker:
    """The leader's view of its process-local worker in pool mode (test_kv_pool_ctx_connector_hooks.PoolWorker): the
    window group and the pool; pool mode never probes the store."""

    windowed_group_ids = (WIN, )
    _window_fallback = True

    def __init__(self, pool):
        self.kv_pool = pool

    def sink_blocks(self, layer_group_id):
        return 0

    def stale_blocks(self, layer_group_id, history_length):
        if layer_group_id != WIN:
            return 0, 0
        return 0, max(0, (history_length + 1 - WINDOW_BLOCKS * TPB) // TPB)

    def store_loads_disabled(self):
        return False


@pytest.fixture
def store_config(tmp_path, monkeypatch):
    path = tmp_path / "mooncake.json"
    path.write_text('{"metadata_server": "http://127.0.0.1:8080/metadata", "master_server_address": '
                    '"127.0.0.1:50051", "protocol": "tcp", "device_name": "", "global_segment_size": "1GiB", '
                    '"local_buffer_size": "256MiB", "model_key": "test-model"}')
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(path))
    for name in ("TRTLLM_MOONCAKE_STORE_COPY_ON_SAVE", "TRTLLM_MOONCAKE_STORE_SAVE_DEDUPE",
                 "TRTLLM_MOONCAKE_STORE_ENDPOINT_GC", "TRTLLM_MOONCAKE_STORE_LOOKUP_CACHE",
                 "TRTLLM_MOONCAKE_STORE_EVICTOR", "TRTLLM_MOONCAKE_STORE_WINDOW_REWIND_TAIL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TRTLLM_KV_POOL", "unique")
    return path


def llm_args():
    return SimpleNamespace(
        model="/models/test-model",
        kv_cache_config=SimpleNamespace(tokens_per_block=TPB,
                                        block_reuse_config=SimpleNamespace(swa_endpoint_rewind_tokens=8)),
        tensor_parallel_size=1, pipeline_parallel_size=1, context_parallel_size=1, sparse_attention_config=None,
        enable_attention_dp=True,
        kv_connector_config=SimpleNamespace(connector="mooncake-store", mooncake_store=SimpleNamespace(run_dir=None)))


def make_request(request_id, tokens, urid):
    return SimpleNamespace(
        request_id=request_id, py_request_id=request_id, cache_salt=None, lora_task_id=None, multimodal_hashes=None,
        multimodal_positions=None, multimodal_lengths=None, get_tokens=lambda _beam=0, t=tuple(tokens): list(t),
        py_disaggregated_params=SimpleNamespace(disagg_request_id=urid), is_context_init_state=True,
        py_max_new_tokens=48, is_last_context_chunk=False, context_current_position=0, context_chunk_size=None,
        state=LlmRequestState.CONTEXT_INIT, is_finished_due_to_cancellation=False, py_kv_transfer_timed_out=False)


class CheapStream:
    """The save copier's stream for a cost measurement: dataplane_fakes.StreamOrderedCopies without its per-call scan
    of every queued copy (its checks are the other suites'), so what is counted is the pool's work alone. A copy is
    queued in O(1) and runs when an event after it is waited for, as on a CUDA stream. `staged`: bytes copied into
    anything but the arena's mapped segments (`arena`: [lo, hi) address ranges) -- a host bounce buffer the copy
    engine cannot reach directly."""

    def __init__(self, arena=()):
        self.issued, self.ran, self.arena, self.staged = [], 0, list(arena), 0

    def copy(self, dsts, srcs, sizes, stream):
        for dst, n in zip(dsts, sizes):
            if not any(lo <= dst and dst + n <= hi for lo, hi in self.arena):
                self.staged += int(n)
        self.issued += zip(dsts, srcs, sizes)
        return "batched"

    def record(self, stream):
        return len(self.issued)

    def wait(self, mark):
        for dst, src, n in self.issued[self.ran:mark]:
            ctypes.memmove(dst, src, n)
        self.ran = max(self.ran, mark)

    def query(self, mark):
        return mark <= self.ran

    def release(self, mark):
        pass


def world_for(blocks: int, load_is_move: bool = False, segments: int = 2, timeline: bool = False) -> World:
    """A context rank whose ring holds a pass of CHUNK_BLOCKS full-attention pages (arena segments of BIG_SEG, which
    World and fake_cumem_export read at call time), whose device holds the request's pages and whose save copier
    runs on a CheapStream; `load_is_move`: M4 on (the pool and the directory); `timeline`: request timelines on."""
    saved = ctx_fakes.SEG
    ctx_fakes.SEG = BIG_SEG
    try:
        w = World(slots=blocks + 8, ring_grains=CHUNK_BLOCKS + 8, segments=segments, load_is_move=load_is_move,
                  timeline=timeline, tunables=kc.CtxTunables(admit_wait_s=0.0, write_wait_s=0.0))
    finally:
        ctx_fakes.SEG = saved
    gps = BIG_SEG // GRAIN_BYTES
    w.save_stream = CheapStream([(w.m0.address(Grains(w.m0.machine, int(numa), seg, 0, gps)),
                                  w.m0.address(Grains(w.m0.machine, int(numa), seg, 0, gps)) + BIG_SEG)
                                 for numa, rows in w.export["numa"].items() for seg in range(len(rows))])
    w.streams = [w.load_stream]
    w.save_copier._engine = w.save_stream
    w.save_copier._events = kr.CudaEvents(runtime=FakeCudart(w.save_stream, not_ready=1), sleep=lambda s: None)
    return w


def leader(w: World):
    scheduler = MooncakeStoreConnectorScheduler(llm_args())
    scheduler._worker = PoolWorker(w.pool)
    return scheduler


def count_copy_waits(w: World, ops: Ops) -> None:
    """Every wait for a save copy the executor thread makes inside a hook (`ops.active`) counts, and every stream a save
    copy is issued on is recorded (`ops.streams`)."""
    copier = w.save_copier
    wait, wait_batch, copy = copier.wait, copier._wait_batch, copier._engine.copy
    ops.streams = set()

    def recorded_copy(dsts, srcs, sizes, stream):
        ops.streams.add(int(stream))
        return copy(dsts, srcs, sizes, stream)

    copier._engine.copy = recorded_copy

    def counted_wait(ticket):
        ops.copy_waits += int(ops.active)
        return wait(ticket)

    def counted_wait_batch(batch):
        ops.copy_waits += int(ops.active)
        return wait_batch(batch)

    copier.wait, copier._wait_batch = counted_wait, counted_wait_batch


def drive(w: World, scheduler, ops: Ops, blocks: int, *, rid: int = 1, hand_off: bool = True) -> None:
    """One request of `blocks` whole blocks (and two tokens of a last one) through every executor-thread hook of the
    context side: the V2 scheduler's gate, the reservation (a miss), each pass's metadata and copy-on-save (chunks of
    CHUNK_BLOCKS blocks), then its hand-off -- or, without `hand_off`, its release before one (request_reset). The
    pool's own threads' work in between (the lookup, the bind, the save completer, the mover's answers) runs
    unmeasured, as it runs elsewhere in an executor."""
    urid = 5000 + rid
    tokens = list(range(rid * 1_000_000, rid * 1_000_000 + blocks * TPB + 2))
    request = make_request(rid, tokens, urid)
    ops.run("gate", scheduler.pool_pending_answers, [request])
    w.pump()
    ops.run("gate", scheduler.pool_pending_answers, [request])
    assert ops.run("reserve", scheduler.reserve_prefix, request, 0, rid) == (0, False)
    pages = blocks + 1  # the partial last block has a page too
    fa = list(range(pages))
    total, chunk = len(tokens), CHUNK_BLOCKS * TPB
    for i, lo in enumerate(range(0, total, chunk)):
        size = min(chunk, total - lo)
        request.context_current_position, request.context_chunk_size = lo, size
        request.is_last_context_chunk = lo + size >= total
        live = (lo + size) // TPB
        win = [BAD] * max(0, live - WINDOW_BLOCKS) + list(range(max(0, live - WINDOW_BLOCKS), pages))
        data = RequestData(request_id=rid, new_tokens=tokens if i == 0 else [], new_block_ids=[], computed_position=lo,
                           num_scheduled_tokens=size, current_block_ids_by_layer_group=[win, fa])
        output = SchedulerOutput(new_requests=[data]) if i == 0 else SchedulerOutput(cached_requests=[data])
        started, before = time.perf_counter(), ops.ops["pass"]
        metadata = ops.run("pass", scheduler.build_connector_meta, output)
        ops.run("pass", w.pool.snapshot, metadata.saves)
        ops.passes += 1
        ops.pass_ops.append(ops.ops["pass"] - before)
        ops.pass_wall_max = max(ops.pass_wall_max, time.perf_counter() - started)
        w.pool.complete_saves()
        w.pump()
    if hand_off:
        assert w.pool.verdict(rid).ok
        assert ops.run("handoff", w.pool.handoff, rid, [("gen0", 1, urid)], max_new=48)
        assert not ops.run("handoff", scheduler.request_finished, request, [])
    else:
        request.state = LlmRequestState.DISAGG_TRANS_ERROR
        ops.run("release", scheduler.request_reset, request)
    w.pump()


def _request(blocks: int, hand_off: bool, count: bool, load_is_move: bool = False) -> SimpleNamespace:
    w = world_for(blocks, load_is_move)
    gc.collect()
    gc.disable()  # the timed run times the pool, not a collection of the worlds before it
    try:
        ops = Ops(count)
        count_copy_waits(w, ops)
        drive(w, leader(w), ops, blocks, hand_off=hand_off)
        assert not w.violations()
        copier = w.save_copier.stats
        return SimpleNamespace(
            ops=ops, messages=w.directory.counts["requests"] + w.directory.counts["sent"],
            mover_posts=w.pool.counts["sign_tasks"], submits=copier["submits"], batches=copier["batches"],
            copies=copier["copies"], streams=set(ops.streams), save_stream=w.save_copier.stream,
            staged=w.save_stream.staged, events=w.save_copier._events.stats(),
            event_calls=dict(w.save_copier._events._rt.calls),  # the runtime's own count, not CudaEvents'
            event_flags=set(w.save_copier._events._rt.created_flags),
            regions=max(len(w.device.regions(g.group_id, 0)) for g in w.layout.groups),
            batch_pages=w.save_copier.batch_pages, inflight_waits=copier["inflight_waits"] + copier["guard_waits"],
            hook_ms={k: v.quantiles() for k, v in w.pool.hook_ms.items()}, slow_hooks=w.pool.counts["slow_hooks"])
    finally:
        gc.enable()
        w.close()
        del w
        gc.collect()  # a 4k-block world's device and arenas before the next one


def measure(blocks: int, hand_off: bool = True, load_is_move: bool = False) -> SimpleNamespace:
    """One request of `blocks` blocks (`drive`) twice: its operations counted, then timed (the rank's counters and
    the pool's hook timers from the timed run)."""
    counted = _request(blocks, hand_off, True, load_is_move)
    timed = _request(blocks, hand_off, False, load_is_move)
    timed.blocks, timed.ops_by_hook, timed.pass_ops = blocks, dict(counted.ops.ops), list(counted.ops.pass_ops)
    timed.hashed = counted.ops.hashed
    timed.copy_waits = counted.ops.copy_waits + timed.ops.copy_waits
    return timed


def check(small, large) -> None:
    """The budget of one 1k-block (`small`) and one 4k-block (`large`) request: one AssertionError listing every
    part it broke."""
    broken = []

    def need(ok, what):
        if not ok:
            broken.append(what)

    for name in EXECUTOR_HOOKS:
        if name in large.ops_by_hook:
            need(large.ops_by_hook[name] <= LINEAR_SLACK * 4 * max(small.ops_by_hook[name], 1) + 1000,
                 f"{name}: {large.ops_by_hook[name]} ops at {large.blocks} blocks against {small.ops_by_hook[name]} at "
                 f"{small.blocks}: more than linear in the chain")
    need(max(large.pass_ops) <= LINEAR_SLACK * max(small.pass_ops), f"a pass of {CHUNK_BLOCKS} blocks costs "
         f"{max(large.pass_ops)} ops on a {large.blocks}-block chain against {max(small.pass_ops)} on a "
         f"{small.blocks}-block one: a pass grows with the chain")
    budget_s = HOOK_BUDGET_MS * WALL_SLACK / 1e3
    for m in (small, large):
        ops = sum(m.ops_by_hook.get(name, 0) for name in EXECUTOR_HOOKS)
        need(ops <= OPS_PER_BLOCK * m.blocks, f"{ops} ops for a request of {m.blocks} blocks")
        if getattr(sys, "monitoring", None) is not None:
            need(m.hashed >= m.blocks, f"gate: {m.hashed} block hashes counted for {m.blocks} blocks: the counter "
                 "missed the chain's hashing")
        need(m.messages <= MESSAGES_PER_REQUEST, f"{m.messages} directory messages for a request of {m.blocks} blocks")
        need(m.mover_posts <= MOVER_POSTS_PER_PASS * m.ops.passes, f"{m.mover_posts} mover posts in {m.ops.passes} "
             "passes")
        need(m.submits <= m.ops.passes, f"{m.submits} copier submits in {m.ops.passes} passes")
        need(m.streams <= {m.save_stream}, f"save copies issued on streams {sorted(m.streams)}, not only the save "
             f"copier's {m.save_stream}")
        need(m.copies <= 2 * m.regions * (m.blocks + m.ops.passes * (WINDOW_BLOCKS + 1)), f"{m.copies} copies for a "
             f"request of {m.blocks} blocks")
        need(m.staged == 0, f"{m.staged} B of saves copied into memory outside the arena (a staging buffer)")
        per_pass = math.ceil((CHUNK_BLOCKS + WINDOW_BLOCKS + 1) / m.batch_pages) + 1
        need(m.batches <= m.ops.passes * per_pass, f"{m.batches} copy batches in {m.ops.passes} passes")
        destroyed, created = m.event_calls.get("destroy", 0), m.event_calls.get("create", 0)
        need(destroyed == 0, f"{destroyed} CUDA events destroyed while serving")
        need(created <= per_pass, f"{created} CUDA events created in {m.ops.passes} passes: more than one pass's "
             "batches have")
        need(m.event_flags <= {FakeCudart.cudaEventDisableTiming}, f"CUDA events made with flags {m.event_flags}")
        need(m.copy_waits == 0 and m.inflight_waits == 0, f"the executor thread waited for copies: "
             f"{m.copy_waits} waits, {m.inflight_waits} in-flight waits")
        need(m.ops.pass_wall_max <= budget_s, f"a pass took {m.ops.pass_wall_max * 1e3:.1f} ms")
        for name in ("reserve", "handoff", "release"):
            need(m.ops.wall[name] <= budget_s, f"{name} took {m.ops.wall[name] * 1e3:.1f} ms")
        need(m.ops.wall["gate"] <= budget_s * m.blocks / 1024, f"the gate took {m.ops.wall['gate'] * 1e3:.1f} ms")
        need(m.slow_hooks == 0, f"{m.slow_hooks} hook calls over {kc.SLOW_HOOK_MS} ms")
        for name in ("snapshot", "pending", "handoff", "release"):
            quantiles = m.hook_ms.get(name) or {}
            need(quantiles.get("max", 0.0) <= HOOK_BUDGET_MS * WALL_SLACK, f"{name}: {quantiles} ms per call")
    assert not broken, "; ".join(broken)


def profile_request(blocks: int, top: int = 25) -> str:
    """cProfile of one request of `blocks` blocks through every hook (the pool's threads' work included), sorted by
    own time: a stall's first suspect list."""
    w = world_for(blocks)
    try:
        scheduler = leader(w)
        profiler = cProfile.Profile()
        profiler.enable()
        drive(w, scheduler, Ops(), blocks)
        profiler.disable()
    finally:
        w.close()
    out = io.StringIO()
    pstats.Stats(profiler, stream=out).sort_stats("tottime").print_stats(top)
    return out.getvalue()


# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("load_is_move", [False, True], ids=["m4_off", "m4_on"])
@pytest.mark.parametrize("hand_off", [True, False], ids=["handed_off", "released"])
def test_every_executor_thread_hook_stays_inside_its_budget_at_1k_and_4k_blocks(store_config, hand_off, load_is_move):
    small, large = measure(1024, hand_off, load_is_move), measure(4096, hand_off, load_is_move)
    print(f"\nHOT PATH {'hand-off' if hand_off else 'release'}: ops 1k {small.ops_by_hook} 4k {large.ops_by_hook}, "
          f"per pass {max(small.pass_ops)} / {max(large.pass_ops)}; ms 1k "
          f"{({k: round(v * 1e3, 2) for k, v in small.ops.wall.items()})} 4k "
          f"{({k: round(v * 1e3, 2) for k, v in large.ops.wall.items()})}; pass max ms "
          f"{small.ops.pass_wall_max * 1e3:.2f} / {large.ops.pass_wall_max * 1e3:.2f}; messages {small.messages} / "
          f"{large.messages}; mover posts {small.mover_posts} / {large.mover_posts}; submits {small.submits} / "
          f"{large.submits}; batches {small.batches} / {large.batches}")
    check(small, large)


#: The constant-size hooks' wall time per call, untraced (reported; the M1 lead's line for a real executor-thread cost)
HOOK_CALL_FLAG_US = 50.0
HOOK_CALL_REQUESTS = 40


def test_constant_size_hooks_wall_time_per_call(store_config):
    """The executor thread's constant-size hooks -- the gate's second call (the answer in), the reservation, the
    hand-off (CtxPool.handoff, the leader's request_finished), the release and a gap after a launch outside the tree
    sample's window -- timed untraced over HOOK_CALL_REQUESTS requests of 64 blocks in one world, half handed off,
    half released: p50 / p99 / max in us, printed (HOOK CALLS) and flagged above HOOK_CALL_FLAG_US; the budget is
    HOOK_BUDGET_MS a call."""
    w = world_for(64, segments=8)
    try:
        scheduler, ops = leader(w), Ops()
        for i in range(HOOK_CALL_REQUESTS):
            drive(w, scheduler, ops, 64, rid=100 + i, hand_off=i % 2 == 0)
        kvm = SimpleNamespace(drop_committed_blocks=lambda scope, tokens, ranges: {"matched_blocks": 0})
        for _ in range(200):
            ops.run("gap_idle", w.pool.after_launch, kvm, None)
    finally:
        w.close()
    out = {}
    for name in ("gate", "reserve", "handoff", "release", "gap_idle"):
        calls = sorted(ops.calls[name][1::2] if name == "gate" else ops.calls[name])
        us = [t * 1e6 for t in calls]
        out[name] = {"n": len(us), "p50": round(us[len(us) // 2], 1), "p99": round(us[min(len(us) - 1,
                     int(0.99 * len(us)))], 1), "max": round(us[-1], 1)}
    flagged = sorted(k for k, q in out.items() if q["p50"] > HOOK_CALL_FLAG_US)
    print(f"\nHOOK CALLS us {out}; over {HOOK_CALL_FLAG_US:g} us at p50: {flagged or 'none'}")
    assert all(q["p50"] <= HOOK_BUDGET_MS * 1e3 for q in out.values()), out


def _message_per_block(monkeypatch):
    entry = kc.CtxPool._snapshot_entry

    def snapshot_entry(self, e, step, rows, taken):
        entry(self, e, step, rows, taken)
        with self._lock:
            for _page in e.pages:
                self._send_locked(None, "copied", rid=str(e.request_id), tasks=[])

    monkeypatch.setattr(kc.CtxPool, "_snapshot_entry", snapshot_entry)


def _copy_sync_per_page(monkeypatch):
    def submit(self, copier, plan, *, source=None, then=None):
        dsts, srcs, sizes, ends = plan
        start, ticket = 0, None
        for end in ends:
            ticket = copier.submit(dsts[start:end], srcs[start:end], sizes[start:end], source=source)
            copier.wait(ticket)
            start = end
        return copier.submit([], [], [], source=source, then=then)

    monkeypatch.setattr(kc.CtxPool, "_submit", submit)


def _staged_through_host(monkeypatch):
    entry = kc.CtxPool._snapshot_entry

    def staged(self, e, step, rows, taken):
        before = len(rows)
        entry(self, e, step, rows, taken)
        bounce = getattr(self, "_bounce", None)
        if bounce is None:
            bounce = self._bounce = (ctypes.c_ubyte * (1 << 20))()
        for i in range(before, len(rows)):  # each page through a host buffer of its own, then into the arena
            device, _spans = rows[i]
            rows[i] = (device, [(ctypes.addressof(bounce), sum(n for _a, n in device))])

    monkeypatch.setattr(kc.CtxPool, "_snapshot_entry", staged)


def _event_per_batch(monkeypatch):
    monkeypatch.setattr(kr.CudaEvents, "release", lambda self, event: self._rt.cudaEventDestroy(event))


def _index_per_block(monkeypatch):
    ordinal = kc._Req.ordinal

    def rebuilt(self, block_hash):
        self.index = None
        return ordinal(self, block_hash)

    monkeypatch.setattr(kc._Req, "ordinal", rebuilt)


def _busy_poll_per_page(monkeypatch):
    regions = kc.CtxPool._snapshot_entry

    def polling(self, e, step, rows, taken):
        for _page in e.pages:
            for _ in range(200):  # a poll(0) / sleep(0) loop around a non-blocking check
                self.ring.free_grains()
        regions(self, e, step, rows, taken)

    monkeypatch.setattr(kc.CtxPool, "_snapshot_entry", polling)


def _untraced_hashing(monkeypatch):
    """A counter's blind spot (job 2155687: sys.settrace on Python 3.12 counted the first 1k gate's hashing as almost
    nothing): the chain's hashing runs outside the count."""
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import keys

    extend = keys.BlockHashChain.extend
    mon = sys.monitoring

    def untraced(self, tokens):
        events = mon.get_events(OPS_TOOL)
        mon.set_events(OPS_TOOL, 0)
        try:
            return extend(self, tokens)
        finally:
            mon.set_events(OPS_TOOL, events)

    monkeypatch.setattr(keys.BlockHashChain, "extend", untraced)


@pytest.mark.parametrize("regression, broken", [
    (_message_per_block, "directory messages for a request"),
    (_copy_sync_per_page, "copier submits in"),
    (_copy_sync_per_page, "the executor thread waited for copies"),
    (_staged_through_host, "outside the arena"),
    (_event_per_batch, "CUDA events destroyed while serving"),
    (_event_per_batch, "CUDA events created in"),
    (_index_per_block, "a pass grows with the chain"),
    (_index_per_block, "more than linear in the chain"),
    (_busy_poll_per_page, "ops for a request of"),
    (_untraced_hashing, "the counter missed the chain's hashing"),
], ids=["message_per_block", "copy_sync_per_page-submits", "copy_sync_per_page-waits", "staged_through_host",
        "event_per_batch-destroys", "event_per_batch-creates",
        "index_per_block-pass",
        "index_per_block-request", "busy_poll_per_page", "untraced_hashing"])
def test_each_regression_the_stall_was_suspected_of_breaks_its_part_of_the_budget(store_config, monkeypatch,
                                                                                  regression, broken):
    regression(monkeypatch)
    with pytest.raises(AssertionError, match=broken):
        check(measure(1024), measure(4096))



# ---------------------------------------------------------------------------------------------------------------
# M4 load-is-move: one `moved` a bind, O(1) on the executor thread


def _continued(blocks: int, load_is_move: bool):
    """A stored chain of `blocks` blocks continued by the next turn (its load moves them all, read back whole), then
    the scheduler's admission note and its first pass (eight new blocks), counted: (operations by hook, `moved` sent,
    blocks they name as moved)."""
    from test_kv_pool_ctx_side import second_turn

    w = world_for(blocks, load_is_move, segments=4)
    try:
        hashes = chain(blocks + 8, 77)
        w.store(hashes, blocks, slot_base=0)
        result, _placed = second_turn(w, 9, hashes, blocks, urid=909)
        assert result.ok, result
        w.pump()
        assert w.pool.verdict(9).ok
        ops = Ops(count=True)
        ops.run("admission", w.pool.note_admission, [], [9])
        for b in range(blocks, blocks + 8):
            w.device.write(FA, b, page_data(FA, 7700 + b))
        saves = [request_transfers(9, [(hashes[b], FA, b) for b in range(blocks, blocks + 8)])]
        ops.run("pass", w.pool.snapshot, saves)
        w.pool.complete_saves()
        w.pump()
        return dict(ops.ops), len(w.sent("moved")), w.pool.counts["moved_blocks"]
    finally:
        w.close()


def test_load_is_move_adds_one_moved_a_bind_and_constant_executor_thread_work():
    on = {b: _continued(b, True) for b in M4_SIZES}
    off = {b: _continued(b, False) for b in M4_SIZES}
    extra = {}
    for b in M4_SIZES:
        (ops_on, moved_on, blocks_on), (ops_off, moved_off, _) = on[b], off[b]
        assert (moved_on, moved_off, blocks_on) == (1, 0, b), (b, on[b][1:], off[b][1:])
        for hook in ("admission", "pass"):
            extra[(b, hook)] = ops_on[hook] - ops_off[hook]
            assert extra[(b, hook)] <= M4_OPS_EXTRA, f"M4 adds {extra[(b, hook)]} operations to {hook} at {b} blocks"
    print(f"\nM4 extra operations {extra}")
    for hook in ("admission", "pass"):  # O(1): what it adds does not grow with the blocks its load moved (a loop over
        # them would add at least 768 more at 1k than at 256; a few dozen operations either way are the noise)
        assert extra[(M4_SIZES[-1], hook)] <= extra[(M4_SIZES[0], hook)] + 200, extra


# ---------------------------------------------------------------------------------------------------------------
# the request timeline: a few times noted a hook, its line written off the executor thread


@pytest.mark.parametrize("hand_off", [True, False], ids=["handed_off", "released"])
def test_the_request_timeline_adds_a_constant_to_every_executor_thread_hook(store_config, monkeypatch, hand_off):
    written_in_hooks = []
    real_log = kc._log
    current = {"ops": None}

    def log(level, text):  # a timeline line written while a hook runs would be formatted on the executor thread
        ops = current["ops"]
        if " timeline " in text and ops is not None and ops.active:
            written_in_hooks.append(text[:80])
        real_log(level, text)

    monkeypatch.setattr(kc, "_log", log)
    extra, per_pass = {}, {}
    w = world_for(1024)  # a counted run first: the first one traced in a process counts fewer operations
    try:
        drive(w, leader(w), Ops(count=True), 1024, hand_off=hand_off)
    finally:
        w.close()
    for blocks in (1024, 4096):
        runs = {}
        for on in (False, True):
            w = world_for(blocks, timeline=on)
            gc.collect()
            gc.disable()  # counted: the hooks' operations, not a collection's finalizers of the worlds before
            try:
                ops = current["ops"] = Ops(count=True)
                drive(w, leader(w), ops, blocks, hand_off=hand_off)
                runs[on] = (dict(ops.ops), list(ops.pass_ops))
                assert w.pool.counts.get("timelines", 0) == int(on)  # its line went out (the directory thread)
            finally:
                gc.enable()
                current["ops"] = None
                w.close()
                gc.collect()
        (on_ops, on_pass), (off_ops, off_pass) = runs[True], runs[False]
        for hook in set(on_ops) | set(off_ops):
            if hook != "pass":
                extra[(blocks, hook)] = on_ops.get(hook, 0) - off_ops.get(hook, 0)
        per_pass[blocks] = max(a - b for a, b in zip(on_pass, off_pass))
    print(f"\nTIMELINE extra operations {extra}, per pass {per_pass}")
    assert written_in_hooks == [], written_in_hooks
    assert all(v <= TIMELINE_OPS_EXTRA for v in extra.values()), extra
    assert all(v <= TIMELINE_PASS_EXTRA for v in per_pass.values()), per_pass
    for (blocks, hook), v in extra.items():  # O(1): the same at 4k blocks as at 1k (a few operations of noise)
        if blocks == 4096:
            assert v <= extra[(1024, hook)] + 50, extra


# ---------------------------------------------------------------------------------------------------------------
# increment 2's tree sample: one chain walked a gap, constant work on the executor thread


def test_the_tree_sample_costs_a_gap_a_constant_and_never_asks_the_directory_on_the_executor_thread(store_config):
    """A window's DUP_CHAINS walks, one a gap (the C++ drop_committed_blocks stood in for by a constant answer): each
    gap's operations stay under DUP_GAP_OPS whether the chains are 64 or 4096 blocks long; a gap outside a window
    costs at most DUP_IDLE_OPS; the directory is asked only from the directory thread (pump_outbox)."""
    per_gap = {}
    for blocks in (64, 4096):
        w = world_for(64)
        try:
            asked = []
            real = w.directory.request
            w.directory.request = lambda op, payload=b"", **f: (asked.append(op), real(op, payload, **f))[1]
            for i in range(kc.DUP_CHAINS):
                w.pool._dup_keys.append(("scope", [i] * blocks, blocks, bytes([i % 251]) * 16 * blocks))
            kvm = SimpleNamespace(drop_committed_blocks=lambda scope, tokens, ranges: {"matched_blocks": blocks})
            idle = Ops(count=True)
            idle.run("gap", w.pool.after_launch, kvm, None)
            assert idle.ops["gap"] <= DUP_IDLE_OPS, idle.ops
            w.pool._dup_at -= kc.DUP_EVERY_S
            gaps = []
            for _ in range(kc.DUP_CHAINS):
                ops = Ops(count=True)
                ops.run("gap", w.pool.after_launch, kvm, None)
                gaps.append(ops.ops["gap"])
            assert "host_prefix" not in asked  # queued, not asked: the executor thread never waits on the directory
            w.pump()
            assert "host_prefix" in asked
            per_gap[blocks] = max(gaps)
        finally:
            w.close()
    print(f"\nTREE SAMPLE operations a gap {per_gap}")
    assert all(v <= DUP_GAP_OPS for v in per_gap.values()), per_gap
