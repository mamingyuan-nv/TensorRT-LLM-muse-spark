# Muse Spark DEP on b690: rebase log (commits 6-11)

Source: `minma/muse-spark-gb300` @ e0f9d3f172 (base fc6d7acc84). Target: b690aa1aff ("b690"). Each engine file was
merged with `git merge-file --diff3` (base fc6d, ours e0f9d3f172, theirs b690). Conflicts were then resolved by hand,
and every hunk was checked for what it does at runtime.

The rules, in priority order:

1. With none of our switches set, the code behaves exactly as b690 does. The competitor recipes must not regress.
2. Nothing that raises our DEP performance is lost.
3. b690's system optimizations stay reachable behind their own switches.

Where both sides implement the same thing, one implementation is kept and the reason is recorded.

The competitor recipes checked were `agentx/musespark/gb300/e2e_pareto/pareto00..07.yaml` on the benchmarking repo's
`origin/main` (397ad8df). All eight run TEP (`enable_attention_dp: false`) and none has a `kv_connector_config`.
pareto00-05 are disaggregated over the Python transceiver; their generation servers use `host_cache_size: 0` and
their context servers a host tier. pareto06/07 are aggregated with a host tier and set `TRTLLM_GPU_KEEPALIVE=1`.

## (6) executor hooks and scheduler

- runtime_hooks.py: the dataclass fields and protocols of both sides, unioned. b690's fields come first, then ours.
- _util.py: our E2 hook call, a no-op without the hook. b690's `_kv_cache_manager_cls is not KVCacheManagerV2` check
  (DFlash KV unification) is kept. A hook-returned subclass would block unification; with the VANILLA drafter that
  does not matter.
- py_executor.py: all 87 of our hunks plus b690's 13 merge with no conflict. The interactions were checked by hand:
  - b690's `_step_loop_stream` wraps our loop.
  - b690's `publish_ready_gen_receives` runs after `_send_kv_async`, so it is also reached on the F3 drain path.
  - b690's gen KV prefetch is non-ADP only.
  - The D8 `adp_context_admission` precondition strings still hold: checked with an AST scan.
  - The DFlash warmup hook is looked up with getattr until dflash.py is ported.
- scheduler_v2.py: the clean merge, plus three edits.
  - The gen-init headroom gate sizes a request as `prepare_disagg_gen_init` allocates it (`_kv_alloc_extra_tokens`).
  - The g11 skip clause is removed.
  - The growth-reserve exemption returns to its pre-g11 form. b690's deferred receive is already
    TRANS_IN_PROGRESS, so it keeps its growth reserve.
- Dropped (g11, 22d088929b): the `py_admit_deferred` benchmark-fill check and both scheduler clauses.

## (7) KV cache manager v2

- Kept from ours:
  - K5 `_mask_stale_ordinals`: the same list, element for element.
  - The bind-prefetch helpers. The reservation loop is split into two helpers with the same checks.
- The one conflict went to b690's `take_disagg_receive_ready`. All of g11 is dropped (`_admit_nosync`, five methods,
  the `prepare_resources` skip).

## (8) disaggregated transport

- bounce/impl.py:
  - `writers_split_layers` is threaded through `reserve`, `_plan_region` and `register_jit`, plus the disabled and
    abstract transports. The 3-way merge left a NameError on any fan-in.
  - `_scatter_blocking` is now b690's single batched copy.
  - The blocking send stream is made with b690's no-argument `_new_stream()`, which its `test_bounce.py` stub needs.
- transfer.py: our JIT/reserve split, with b690's formula for `writers_split_layers` passed to both branches. b690's
  stricter `_fanin_bounce_safe` and `validate_draft_layers` are kept.
- coordinator.py: b690's file, with R9a (`TLLM_ADP_ERROR_VOTE_GATE`) and dl1 applied verbatim.
- g13 is re-hooked on b690's two drop paths: `_publish_ready_gen_receives` ("failed or finished before publication")
  and `forget_request`, when it pops a receive that was never published.
- Dropped (g11): `_admit_nosync`, `_deferred_receives`, `_split_admitted_by_ready`, `_start_deferred_receives`, and
  the release/sync calls in `receive_gen_init`.

## (9) docs / flashinfer

- README: b690's text, plus our DEP bullet (DEP8/DEP4/DEP16).
- flashinfer_trtllm_gen.py is unchanged. Ours (1c7730de41) is upstream dc753d7a64, hunk for hunk, and dc753d7a64 is
  an ancestor of b690.

## (10) tests

- 37 of our test files (36 copied, `test_runtime_hooks.py` union-merged) and one new file. The new
  `test_disagg_unpublished_receive_abandon.py` covers g13 on b690's drop paths.
- The loop-stub tests were updated for `_step_loop_stream`. The g11 tests are retired.
- Not ported here (next step, another agent):
  - the tests of the copy-only commits (1)-(5): the mooncake_store tests, adp_router, head_split_plan, int32 build,
    stream priority, connector reservations / pending-load count, KV digest;
  - the dflash tests;
  - the 95 D8 tests.

  `test_py_executor_f3_veto.py`'s real-manager case imports `test_mooncake_store_rebase` from that set.
- Verification: no torch, numpy or pytest is installed locally, so every file was only `py_compile`d.

## (11) parity with b690 when our switches are unset; overlap decisions

### Default flips (constraint 1)

Each of these used to be on by default and was reachable on a TEP, aggregated or non-Mooncake path. Each is now off
unless set. Our DEP recipe must now set them explicitly.

| switch | was | now | reachable before on | our recipe sets |
|---|---|---|---|---|
| `TRTLLM_SCHED_GEN_GROWTH_RESERVE_TOKENS` | 2048 | 0 | any disagg gen with a GPU-only pool (pareto00-05 gens) | gen: 2048 |
| `TRTLLM_GPU_KEEPALIVE_IDLE_S` | 60 | 0 | wherever `TRTLLM_GPU_KEEPALIVE=1` (pareto06/07). Also `yield_for_work` is now inert without the idle thread, so a forward never waits on fill-gate chunks as b690's never did. | ctx+gen: 60 |
| `TRTLLM_SCHED_CTX_PAGE_BUDGET` | on for a GPU-only pool | off unless 1 | any KVCM v2 context server or aggregated server without a host tier | ctx: 1 |
| `TLLM_VETO_DRAIN_ITERS` | 4 | 0 | ADP + overlap, any model (b690's DEP targets) | ctx+gen: 4 |
| `TRTLLM_ADP_PAD_RESERVE` | on | off unless 1 | ADP + KVCM v2 | ctx+gen: 1 |
| `TLLM_CTX_UNSENT_CONNECTOR_SAVE_GUARD` | 1 | 0 | any KV connector on a disagg context server | ctx: 1 |
| `TLLM_ADP_VERDICT_REPORT_S` (log) | 60 | 0 | ADP | optional: 60 |
| page-release counts (log) | always | `TRTLLM_SCHED_PAGE_RELEASE_LOG=1` | any KVCM v2 preempt/suspend | optional |
| `[kv-bounce] send stream mode` (log) | always | only for a non-default mode | any bounce transport | - |

Two more changes outside the flips:

- `KvCacheConnectorManager.revert_unforwarded_saves` now clears the worker's bound metadata only when the scheduler
  implements `revert_unforwarded_saves`. That is our Mooncake scheduler; other connectors keep b690's behaviour.
- transceiver.py (copied in (2)) looked up the dflash TTL hook directly. b690's dflash.py has no such hook, so every
  Python transceiver failed at construction, including pareto00-05. It now uses getattr. Its docstrings no longer
  mention `TLLM_V2_ADMIT_NOSYNC`.

Recipe changes needed:

- Add the "our recipe sets" column above.
- Remove `TLLM_V2_ADMIT_NOSYNC`.

### Our remaining default-on behaviour, and why the competitor recipes cannot reach it

- **dl1** (failed context send releases its pages) and **g13** (CANCEL_SESSION for a receive dropped before
  publication) have no switch. They act only on the failure and cancel paths of a disaggregated transfer. Kept on by
  decision. pareto06/07 have no transceiver. pareto00-05 reach them only when a send fails, or when a request is
  cancelled or fails inside the one step its receive waits on the fence. b690 would leak there until the 600 s timeout.
- **Mooncake store** defaults (`TRTLLM_MOONCAKE_STORE_LEDGER=1`, `_WINDOW_FIRST=1`, `_WINDOW_FALLBACK=1`, async loads,
  `_LOAD_THREADS`, `_PROBE_CHUNK`, `_LOAD_RETRIES`, `_MASTER_ADDRESS_WAIT_S` and the endpoint-GC sub-defaults) act only
  with `kv_connector_config: connector: mooncake-store`. None of pareto0* has a connector.
- **`kv_cache_connector.py` always-on changes** act only with a KV connector, and none of pareto0* has one:
  dummy-request filtering, the `current_block_ids_by_layer_group` field, negative-id failed loads (only when a worker
  reports failures, which only ours does), the `num_sink_tokens` layout field, and the ADP owner-local branches (gated
  by `enable_attention_dp`, which b690 refuses with a connector).
- **Sub-knob defaults** of opt-in features are inert unless the parent switch is set:
  - `TRTLLM_SCHED_CTX_AGED_FIRST_PASSES=20` and `_AGED_OVER_BOUND=1` (need `TRTLLM_SCHED_CTX_AGED_FIRST=1`);
  - `TLLM_ADP_ROUTE_NEW_REQ_TOKENS=8192` (needs `TLLM_ADP_ROUTE_BY_REMAINING=1`);
  - `TLLM_V2_CTX_COST_HOL_FLOOR_TOKENS` (needs cost chunking);
  - `TRTLLM_SCHED_BIND_PREFETCH_{MAX_INFLIGHT,RESERVE_TOKENS}` (need `TRTLLM_SCHED_BIND_PREFETCH=1`);
  - `TRTLLM_KV_BOUNCE_JIT_WAIT_MS=1000` (needs `TRTLLM_KV_BOUNCE_JIT=1`);
  - `TLLM_HEAD_SPLIT_PLANNER=greedy` (needs a model with a head-split hook, i.e. D8);
  - `TRTLLM_KV_BOUNCE_HEADROOM_FRACTION=0.5`, which equals b690's fixed clamp.
- **Behaviour-neutral, always on:**
  - K5 mask: the same list as b690's loop.
  - The scheduler's lockstep stop-reason dict: host bookkeeping only, no output unless dynamic cost is on.
  - NVTX sub-ranges in `_schedule`.
  - `_last_tp_batch_sizes` (ADP only).
  - The extra `trtllm_gen_*=False` arguments of the CuTe DSL runners and the `tactic=None` path of the catalog MoE
    runner: b690's call as before.
  - RuntimeHooks fields: None unless the D8 model declares them.

### Overlaps judged for a DEP disaggregated deployment

The deployment: ctx DEP4/8, gen DEP8/16, Mooncake, KVCM v2.

- **Receive fence polling (b690 3752d88e8e + c65e7d7698) vs g11.** Same mechanism: do not block the executor thread
  on the gen-init receive-ready event; poll it and publish when it has completed. b690's is better for DEP:
  - It takes ownership of the event, so there is no "no event = ready" ambiguity.
  - It moves the request to TRANS_IN_PROGRESS at once, so the scheduler needs no `py_admit_deferred` flag and the
    benchmark-fill check is unaffected.
  - It publishes right after the previous forward completes, where g11 waited for the next iteration's poll: lower
    publish latency.
  - It is on by default exactly for our gen (KVCM v2, overlap, PP1, no connector) and is rank-local, so it is
    ADP-safe.

  Cost: one `event.query()` per waiting request per poll. Risk: none known; it is b690's default path. Kept b690's,
  dropped g11, re-hooked g13 (the leak g11 had fixed now lives on b690's drop paths).
- **Stream-ordered events (b690 b5ca973040, `TLLM_KV_CACHE_MANAGER_V2_STREAM_ORDERED_EVENTS`) vs E5
  (`TLLM_KVCM2_MERGE_SKIP_COMPLETED`).** Both are C++ (`cudaEvent.cpp`), handled at the C++ step.
  - E5 drops completed events before `mergeEvents`, saving the temporary-stream merge (two waits and a record).
  - b690's `mergeEvents` keeps the latest event per known stream and then drops completed ones: a superset of E5. It
    also elides same-stream waits in `waitInStream`, at the cost of an event-record registry.
  - Better in principle: b690's. But it is unmeasured on our DEP4 ctx, and E5 is what our recipe runs.
  - Decision for the C++ step: keep both reachable. Make E5's pre-pass skip itself when stream-ordered mode is on, so
    the two never do the same work. A/B `STREAM_ORDERED_EVENTS=1` against `MERGE_SKIP_COMPLETED=1` on ctx DEP4; drop
    E5 if it shows no loss.
- **SPF aging (b690 fff1a0353b / 797881ad0a / f09f7092c4) vs our aged-first (`TRTLLM_SCHED_CTX_AGED_FIRST`) and
  started bound.** Same goal: no starvation of long cold prompts. The mechanisms differ.
  - b690's acts inside the shortest-prefill-first sort key (max-age lead, paced; first-chunk tier).
  - Ours acts in `_bound_started_contexts`, which re-orders after SPF (aged, then one-chunk, then continuing, then
    multi). It is coupled to the started-context bound and share our DEP ctx needs against page pressure with deep
    prompts, and it adds a wall-clock floor and a one-start-over-bound exception gated on recent page refusals.
  - With our bound on, b690's tiers are re-sorted away, so its knobs cannot act; with it off, b690's work as designed.
  - Not redundant code: disjoint functions. For DEP, ours is the right one. b690's knobs stay reachable; leave them
    unset while ours are on. An A/B candidate only with the started bound off.
- **SWA endpoint retire (b690 ae209aeca2, `TRTLLM_KV_SWA_ENDPOINT_RETIRE`) vs our Mooncake endpoint GC
  (`TRTLLM_MOONCAKE_STORE_ENDPOINT_GC`).** Different tiers, so not redundant.
  - b690 frees superseded per-conversation SWA endpoint pages in one rank's GPU radix tree. It needs a later turn of
    the same `conversation_id` on the same manager.
  - Ours removes superseded window objects from the shared store, for all ranks, lease-aware.
  - Under DEP with load-balanced ctx routing a turn rarely returns to the same rank (1 in 32), and conversation ids need
    the client's `x-session-id`. So for DEP, endpoint GC is the one that matters.
  - Keep both. b690's is an A/B candidate only with conversation-sticky routing. Its interplay with Mooncake
    copy-on-save and pending saves is UNVERIFIED: do not combine without a test.
- **Scheduler headroom.** Our gen-init growth reserve has no b690 counterpart. b690 contributed `_kv_alloc_extra_tokens`
  (a drafter block that shares the manager), which our gate now uses for sizing. b690's gen KV prefetch admits beyond
  `max_num_active_requests` but refuses ADP, so it is not applicable to DEP.
- **Receive and bounce paths.** Both sides fixed TP head fan-in: ours with `_JIT_HEAD_FANIN` (removed in combo7), b690
  with `writers_split_layers`. Kept b690's and threaded it into our JIT path. b690's batched scatter replaces our
  per-writer loop (a correctness fix). Our JIT grant, direction-scoped regions and non-blocking send stream have no b690
  counterpart and stay opt-in.
- **Duplicate fix:** FlashInfer split-KV per launch (dc753d7a64) is identical on both sides; b690's file is kept.

### b690 optimizations reachable on this branch: A/B candidates for DEP

- Receive fence polling: on by default for our gen; replaces g11. Compare against g11's numbers.
- `TRTLLM_TORCH_MEM_SAFETY_MARGIN_MB` with the cuBLAS prewarm (b690 default 32 MiB, already active). Try a larger
  margin together with a higher `free_gpu_memory_fraction` on ctx.
- KVCM v2 host-overhead switches `TLLM_KV_CACHE_MANAGER_V2_KEY_CHAIN_MEMO`, `_STREAM_ORDERED_EVENTS` and
  `_LAZY_SLOT_SCRUB`. They need the C++ rebuild from b690; ctx DEP4 has thousands of blocks per admission.
- `TRTLLM_KV_DEFER_CLOSE=1` (deferred cache close in the overlap loop).
- SPF `TRTLLM_SCHED_SPF_MAX_AGE_PASSES`, `_AGED_LEAD_EVERY` and `_FIRST_CHUNK_MAX_WAIT_PASSES`: only with the started
  bound off.
- `TRTLLM_KV_SWA_ENDPOINT_RETIRE`: only with conversation-sticky routing; see above.
- RuntimeHooks `step_loop_on_execution_stream` and `overlap_offsets_applier`: the D8 gen composition would have to
  declare them; this is a code change in D8, not an env switch.
- Not applicable to DEP:
  - gen KV prefetch (refuses ADP);
  - `TRTLLM_MULTI_INSTANCE_CONTEXT_FMHA`: D8 replaces `run_context`, and our vendored `context_mi_fmha` uses a different
    P prescale. Never enable both.

## dflash.py and drafter levers

Sources:
- ours: `speculative/dflash.py`, the D8 drafter levers and their tests at e0f9d3f172;
- b690: `speculative/dflash.py` (0f6cff3c0f unified draft KV, ff0697bc9f split store, aaba1deabc TRTLLM drafter + RS).

dflash.py starts from b690's file. The 3-way merge (base fc6d) gave 5 conflicts, all resolved by hand. Then every hunk
of ours was re-applied on b690's structure.

### What was ported

- Hooks (ours 17-19, 58-158), unchanged: `WindowArenaInplace` / `set_window_arena_inplace`, `set_draft_topk`,
  `set_draft_logit_fold`, `set_draft_ctx_hoist`.
- Option A (`TRTLLM_DFLASH_DISAGG_STATE`) and its TTL, unchanged:
  - `DFlashDisaggState` (fabric VMM staging, warmup skip, ready release);
  - `set_disagg_state_transfer_timeout`, `set_disagg_state_warmup`.

  One reorder, the S1 collision: `DFlashSpecMetadata.prepare` now collects the new slots and installs them after
  b690's batched `worker._write_ctx_len(assigned)`. Installed inside the loop, as in ours, the deferred `{slot: 0}`
  write would overwrite the installed length and base (host and device). The request would then draft from an empty
  window. `test_prepare_installs_on_first_slot_assignment` now also checks the device lengths.
- In-place arena, rebuilt inside b690's helpers:
  - `_store_step_context` bounds the columns by the slot's logical width `_ctx_cols` in place, and by
    `_ctx_k_buf.size(2)` otherwise (b690's bound, unchanged). The dense write adds `_ctx_off[slot]`.
  - `_settle_context` calls `_advance_ctx_window` in place, `_compact_ctx_window` otherwise.
  - `_drafter_inputs` returns the one-column-stride views and `_ctx_virtual_rows` in place.
  - `_empty_dummy_slot` also zeroes `_ctx_off[dummy]`. b690 empties the dummy slot after every length add; in place,
    "empty" includes the window offset, as for any slot reset to length 0.
  - The arena attributes are read with getattr in the helpers, because b690's own tests borrow them on fake workers.
    Class-level defaults cover workers built with `object.__new__`.
- Context hoist: `_store_step_context(..., *, hoisted=None)`. The new parameter is keyword-only; b690's TEP
  `context_kv_fork` calls the method positionally. With the hoist, the store skips the projection and
  `precompute_context_kv`. `prepare_1st_drafter_inputs` joins the hoist where it calls the store.
  - The hoist's positions now use b690's rows per request (`gen_hs.shape[0] // num_gens`), not `runtime_draft_len + 1`.
    The two are equal whenever the target runs `max_draft_len + 1` rows.
- Served-length follow (`_refresh_served_length`): ported, but now **opt-in**. The switch is
  `TRTLLM_DFLASH_SERVED_LENGTH_FOLLOW=1`; unset, it follows `TRTLLM_DFLASH_DISAGG_STATE`. Our DEP recipe sets the
  latter, so it needs no new line. Unset, the worker keeps the length it was sized with, as b690 does.
  (`_served_max_ctx` is the same computation as b690's inline code.)
- S2: 0-row drafter collectives, kept. Dormant: no b690 module sets `collective_over_tp` or
  `collective_modules_in_order`.
- Logit fold and full-vocabulary top-k hooks: as in ours. The fold's table is built from the drafter's own
  `apply_draft_logit_transform`, which on b690 is the one-pass soft cap. Its bitwise reference therefore moved with it,
  automatically.
- py_executor.py: the getattr workaround for `set_disagg_state_warmup` is replaced by the direct import (ours).
- transceiver.py is not touched. Commit (11)'s getattr lookup of `set_disagg_state_transfer_timeout` now resolves to
  the ported function. That function only sets the TTL global; it acts only when Option A is on.

### Unset switches == b690

With none of our switches set (Option A, served-length follow, an installed in-place arena, hoist, fold, top-k), every
b690 path runs the same statements in the same order:

- the hooks return early (`_launch_ctx_hoist`, `_logit_fold_ready`, `_join_ctx_hoist`);
- `_store_step_context` issues b690's launches;
- `prepare` installs nothing;
- `_lazy_init_ctx_buffers` allocates b690's shapes.

Host-only additions: an `installs` list in `prepare`, a few attribute reads, and the `set_disagg_state_warmup` global.
The competitor's TRTLLM / unified-KV recipes take none of the new branches.

### Drafter levers (D8)

Audited against b690's step:
- the dummy slot is emptied every step;
- `_settle_context` compaction;
- the fused draft logit transform;
- the RS hooks in `interface.py`;
- forced-acceptance semantics.

`interface.py`'s strict acceptance and `_apply_force_accepted_tokens` are unchanged in b690, so the fold's force plan
stands. `prepare_for_spec_dec` and the attention metadata are unchanged too.

- `verify_fold`: the kernel is unchanged.
  - Under b690 the step starts with the dummy slot at (0, 0, 0), and the fold reads it as the built-in does.
  - The written-out store in `step_fold.prepare_1st_drafter_inputs` now ends in the built-in `_commit_context`: length
    add, clamp, dummy emptied, `_settle_context`. With no target features it uses `_drafter_context_lengths`, and its
    inputs come from `_drafter_inputs`.
  - `_fold_col_max` mirrors the ported column bound.
  - New guard: K + 1 must equal `_draft_tokens_per_req`, the rows per request that b690's store takes.
  - It engages only where the built-in takes `_sample_and_accept_draft_tokens_base`. A rejection-sampled batch runs
    the built-in methods.
- `store_fold`: `_d8_store_lens_kernel` gained `dummy_slot` and `EMPTY_DUMMY`. After the whole-buffer clamp it zeroes
  the dummy's length, base and offset, then advances the window, which is b690's order. The reference and `is_valid`
  follow, and step_fold passes `int(self._dummy_slot)`; the build call passes 1 so the same variant is compiled.
  **Gated off**: `gen_levers.install_step_folds` skips `store_fold` with one WARNING unless
  `MUSESPARK_OPEN_DEP8_STORE_FOLD_B690_VALIDATED=1`. The kernel change has not run on a GPU. Set it after these pass
  on GB300:
  - `test_store_fold_op_is_bitwise_its_reference[dummy_emptied]`;
  - `test_worker_fold_is_bitwise_the_builtin_eager[store=True]`;
  - `test_worker_fold_graph_replay_is_bitwise_the_builtin[store=True]`.

  Until then, folded steps store through the built-in statements.
- `path_walk_tail`: unchanged. `_apply_dflash2_selector`, `select_candidate_path`, the TEP `draft_path_walk_tail`
  and `sample_draft_tokens`' greedy branch are b690-unchanged. It declines advanced (RS) draft sampling.
- `drafter_arena_inplace`, `drafter_ctx_hoist`: re-implemented inside the b690 helpers (above); `arena_relocate` is
  unchanged.
- `drafter_topk_fused`, `drafter_logit_fold`, `drafter_topk_v2`: unchanged. The reference is b690's transform via the
  table.
- New, log-only: `gen_levers.aligned_mode_notes` names the dense-arena and greedy-only levers that stay inert under a
  non-VANILLA drafter or RS. See ALIGNED_SPEC_DECODE.md.

### Tests

- Ported, from ours: the 6 `speculative/hw_agnostic/test_dflash_*` files (Option A, ready, TTL, served length, fabric
  NIXL, in-place arena).
- Ported, the D8 tests of these levers:
  - `test_modeling_v2_dep8_{verify_fold,path_walk_tail,drafter_ctx_hoist,gen_levers}.py`;
  - `ops/spec/test_modeling_v2_{arena_relocate,vocab_topk,vocab_topk_fold,vocab_topk_v2}.py`.
- Updated:
  - The worker stand-ins set `_dummy_slot`.
  - verify_fold: `assert_same` also pins the emptied dummy slot, and the store_fold op test gains a stale dummy
    entry.
  - served length: an autouse fixture turns the follow on, and a new test pins the unset (b690) behaviour.
  - New tests: the in-place dummy offset, `_settle_context` advancing in place, the store_fold gate, and
    `aligned_mode_notes`.
- Only `py_compile`d here; nothing was run.

### Recipe changes needed

- Set `MUSESPARK_OPEN_DEP8_STORE_FOLD_B690_VALIDATED=1` on gen once the store_fold tests above pass; otherwise
  `store_fold` is skipped.
- None for the served-length follow: it rides on `TRTLLM_DFLASH_DISAGG_STATE=1`.
