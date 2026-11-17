# Muse Spark DEP on b690: rebase log (commits 6-10)

Source: `minma/muse-spark-gb300` @ e0f9d3f172 (base fc6d7acc84). Target: b690aa1aff ("b690"). Each engine file was
merged with `git merge-file --diff3` (base fc6d, ours e0f9d3f172, theirs b690). Conflicts were then resolved by hand,
and every hunk was checked for what it does at runtime. Where both sides fixed the same thing, b690's code was kept.
"Unset" means none of our environment switches is set. The competitor recipes checked were
`agentx/musespark/gb300/e2e_pareto/pareto00..07.yaml` on the benchmarking repo's `main`: TEP (no attention DP), no KV
connector, the Python transceiver, disaggregated generation servers with `host_cache_size: 0`, and pareto06/07 set
`TRTLLM_GPU_KEEPALIVE=1`.

## (6) executor hooks and scheduler

- runtime_hooks.py: the dataclass fields and protocols of both sides, unioned. b690's fields come first, then ours.
  The module docstring now names both sides' hooks.
- _util.py: the clean merge, which adds our E2 hook call (no-op without the hook). b690's
  `self._kv_cache_manager_cls is not KVCacheManagerV2` check (DFlash KV unification) is kept. A hook-returned subclass
  would block unification. That does not matter with the VANILLA drafter, so it was left as is.
- py_executor.py: all 87 of our hunks and b690's 13 merge with no conflict. The interactions were checked by hand:
  - b690's `_step_loop_stream` wraps our loop.
  - b690's `publish_ready_gen_receives` runs after `_send_kv_async`, so it is also reached on the F3 drain path.
  - b690's gen KV prefetch is non-ADP only, so it does not touch our late bind.
  - The D8 `adp_context_admission` precondition strings still hold: checked with an AST scan of `__init__`,
    `_schedule` and `_pad_empty_attention_dp_batch`.
  - Changed: the `is_warmup` setter now looks up `set_disagg_state_warmup` with getattr. b690's dflash.py does not have
    it yet; the dflash port is a later step.
- scheduler_v2.py: the clean merge plus three edits.
  - The gen-init headroom gate sizes a request as `prepare_disagg_gen_init` allocates it:
    `getattr(mgr, "_kv_alloc_extra_tokens", mgr.num_extra_kv_tokens)`.
  - The g11 skip clause is removed.
  - The growth-reserve exemption returns to its pre-g11 form (ours at 4415906cf6). b690 moves a deferred request to
    TRANS_IN_PROGRESS at once, so it keeps its growth reserve, as g11's parked request did.
- Not combined: b690's SPF knobs and our aged-first/started bound both re-order context admission. Leave
  `TRTLLM_SCHED_SPF_*` unset while ours are on.
- Dropped (g11, ours 22d088929b): the `py_admit_deferred` benchmark-fill check (b690's deferred request is no longer
  INIT) and both scheduler clauses.

## (7) KV cache manager v2

- Kept from ours: K5 `_mask_stale_ordinals`, which returns the loop's result element for element, and the
  bind-prefetch helpers. The reservation loop is split into `_reserved_prefix_allocated` and
  `_accept_connector_prefix_reservation` with the same checks. The only difference: `kv_cache_map.get` instead of `[]`
  in the error path.
- The one conflict was resolved to b690's `take_disagg_receive_ready`. All of g11 is dropped (`_admit_nosync`, five
  methods, the `prepare_resources` skip). g11 treated "no event" as ready; with b690 taking the event, that would
  publish a receive before its fence.

## (8) disaggregated transport

- bounce/impl.py has two traps.
  - The 3-way merge put b690's `writers_split_layers` gate into our `_plan_region`, which has no such parameter. That
    is a NameError on any fan-in. Fix: the keyword is threaded through `reserve`, `_plan_region` and `register_jit`, on
    the real, disabled and abstract (core.py) transports.
  - Our `_scatter_blocking` kept the per-writer `scatter_contiguous` loop. b690 showed that loop unsafe: the pinned
    metadata buffer is refilled between calls without a sync. Fix: it is now b690's single batched copy; both the
    dispatch-time scatter and each JIT writer use it.
- bounce/impl.py, smaller change: the blocking default send stream is created with b690's no-argument
  `_new_stream()`. b690's `test_bounce.py` stubs `_new_stream` as `lambda self: 0`, and our one-argument call broke
  every test that uses `_make_transport`.
- transfer.py: the one conflict is resolved to our JIT/reserve split, with `writers_split_layers` computed once (b690's
  formula) and passed to both branches. b690's stricter `_fanin_bounce_safe` and `validate_draft_layers` are kept.
- coordinator.py starts from b690's file. R9a (`TLLM_ADP_ERROR_VOTE_GATE`) and dl1 are applied verbatim.
- g13 is re-hooked on b690's two drop paths:
  - `_publish_ready_gen_receives`, when the request failed or finished before publication;
  - `forget_request`, when it pops a still-unpublished entry.

  Both call `_abandon_unpublished_receive`. It is idempotent per request (the entry is removed before the call),
  rank-local, never raises, and does nothing for a transceiver without the method. Its counters live at class level, so
  a coordinator built without `__init__` still works.
- Dropped (g11): `_admit_nosync`, `_deferred_receives`, `_split_admitted_by_ready`, `_start_deferred_receives`, and the
  release/sync calls in `receive_gen_init`.
- Left for later: the docstrings of transceiver.py (copied in (2)) still mention `TLLM_V2_ADMIT_NOSYNC`.
  `transfer._dflash_state()` imports `disagg_state_registry` from dflash.py, so `TRTLLM_DFLASH_DISAGG_STATE=1` fails
  until dflash.py is ported.

## (9) docs / flashinfer

- README: b690's text, plus our DEP bullet updated to DEP8/DEP4/DEP16.
- flashinfer_trtllm_gen.py is unchanged. Ours (1c7730de41) is upstream dc753d7a64, hunk for hunk, and dc753d7a64 is
  an ancestor of b690.

## (10) tests

- Ported 37 of our test files (36 copied, `test_runtime_hooks.py` union-merged) and added one new file:
  - executor: runtime hooks, the `_util` hook, py_executor, scheduler_v2, the KVCM v2 prefix/mask tests,
    unsent-ctx save, keepalive, light broadcast;
  - disaggregation: g13 wire, R9a, dl1, bounce/JIT.
- The loop-stub tests were updated for b690's `_step_loop_stream`:
  - f3_veto: `model_engine = None`;
  - one_response_gather: `_step_loop_stream` is stubbed to `nullcontext`, because the test mocks every `self.X(` the
    loop calls.
- `test_scheduler_v2_gen_headroom.py`: the Mock manager now sets `_kv_alloc_extra_tokens = 0`, and the g11 stub line
  is removed.
- The g13 tests' wording now refers to b690's fence deferral. New `test_disagg_unpublished_receive_abandon.py` covers
  g13 on both drop paths, using b690's harness.
- One test added to `test_kv_bounce_port.py`: JIT registration of a TP fan-in with groups of different slot bytes
  (`writers_split_layers=False`).
- Retired (g11): `test_disagg_coordinator_admit_nosync{,_dropped,_real_manager}.py`,
  `test_disagg_admit_nosync_dropped_peer_released{,_real_manager}.py`,
  `executor/test_kv_manager_v2_admit_nosync_real_manager.py`, and the `py_admit_deferred` stub line of
  `test_benchmark_disagg.py` (b690's file is kept).
- Not ported here, because they cover the copy-only commits (1)-(5): the mooncake_store tests,
  `test_adp_late_bind.py`, `test_adp_router_*`, `test_head_split_plan.py`, `test_int32_request_build.py`,
  `test_compute_stream_priority.py`, `test_kv_connector_{reservations,pending_load_count}.py`, `test_kv_digest_tp.py`,
  the dflash tests and the 95 D8 tests.
- Verification: no torch, numpy or pytest is installed locally, so every file was only `py_compile`d. Nothing was run.

## Where unset behaviour differs from b690

ADP-only, so not reached by the competitor's TEP recipes:

- F2 pad reserve (`TRTLLM_ADP_PAD_RESERVE`, default on): one generation dummy's pages are held per rank.
- F3 veto drain (`TLLM_VETO_DRAIN_ITERS=4`): engages after 4 vetoes. In the non-ADP case it has no effect, because
  there `can_queue == can_queue_this_rank`.
- `TLLM_ADP_VERDICT_REPORT_S=60`: one INFO line per minute.

Reached by the competitor:

- Gen-init growth reserve (`TRTLLM_SCHED_GEN_GROWTH_RESERVE_TOKENS=2048`, default on for a GPU-only pool). It engages
  on the competitor's disaggregated gens and holds gen-init admissions near a full pool. For b690's exact behaviour set
  it to 0.
- Idle keepalive (`TRTLLM_GPU_KEEPALIVE_IDLE_S=60`). It engages wherever `TRTLLM_GPU_KEEPALIVE=1` (pareto06/07): GPU
  chunks run after 60 s without a forward, and each forward first waits for them (at most 0.2 s). Set it to 0 for
  b690's behaviour.
- g13: a CANCEL_SESSION goes to the context peer for a receive dropped before publication (rare: cancel or failure
  inside one step).
- dl1: a failed context send's pages are released (failure path only).
- Log-only additions: page-release counts, the bounce send-stream mode, F1 "on" (it decides nothing without context
  candidates) and the first-use line of the headroom gate.
- No change: KVCM K5 (the same list), bounce/transfer with the switches unset (the same regions, stream, wire bytes and
  batched scatter), and the RuntimeHooks/_util hooks (None).
