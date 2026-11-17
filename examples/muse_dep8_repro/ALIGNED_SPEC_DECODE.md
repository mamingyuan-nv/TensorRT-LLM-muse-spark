# Aligned speculative decoding on the Muse Spark DEP generation server (b690 port)

Question: can our DEP16 (attention-DP) disaggregated generation server run speculative decoding the way the
competitor's recipes do, that is `speculative_config.attention_backend: TRTLLM` plus `use_rejection_sampling: true`
(temperature defaults to 1.0, so every batch is sampled)? What does that cost us?

Line numbers refer to this branch (b690aa1aff + the port, after "D1"-"D3" of the dflash.py and drafter-lever port).
Competitor recipes: `agentx/musespark/gb300/e2e_pareto/pareto00..07.yaml` on the benchmarking repo's `main`. They are
TEP (`enable_attention_dp: false`) with `attention_backend: TRTLLM`, `TRTLLM_DISAGG_SHARED_DRAFT_KV: '1'` on both roles,
and `use_rejection_sampling: true` on the decode / aggregated role only. Our recipe is
`agentx/musespark/gb300_dep/e2e_pareto/muse_spark_ctx8xDEP4_gen1xDEP16_c840.yaml`: VANILLA drafter on both roles,
`TRTLLM_DFLASH_DISAGG_STATE=1` (Option A), RS off. Nothing below was run; "UNVERIFIED" marks what needs a GB300 run.

## Summary

* (a) **Yes in code, never exercised.** b690's built-in DFlash path supports a TRTLLM drafter with shared draft KV
  and rejection sampling on an attention-DP disaggregated generation server. No check refuses the combination.
  Attention DP is handled explicitly. The competitor only ran it on TEP, so every attention-DP piece is UNVERIFIED.
  The switch must happen on both roles. The ctx DEP4 servers must also run the TRTLLM drafter and share its KV, or the
  transceiver refuses the pair.
* (b) Incompatible with the aligned mode:
  * Inert or refused: `drafter_arena_inplace`, `store_fold`, `drafter_window_attention` and Option A. They are built on
    the dense VANILLA arena, which a paged drafter does not have.
  * Never engage (they decline to the built-in step): `verify_fold` and `path_walk_tail`. They assume greedy drafting
    and strict (exact-match) acceptance.
  * Verification-agnostic (keep): `drafter_topk_fused`, `drafter_logit_fold`, `drafter_topk_v2`, `drafter_conv_fused`,
    `drafter_ctx_hoist`, and every target-side lever.
* (c) **Yes, Option A is unnecessary.** With the TRTLLM drafter the prompt's drafter K/V live in the target KV cache
  manager and travel with the KV. Option A must be off: with a paged arena every install fails.
* (d) Lowest-risk path:
  * the built-in b690 DFlash step with the TRTLLM drafter, shared draft KV and RS on gen;
  * only the agnostic levers;
  * a validation ladder first (smoke, acceptance, digest), then an A/B.

  Expected cost: the lost drafter folds (roughly 0.3-0.5 ms per verify step, from the levers' own lab numbers) plus
  RS's own work (target probabilities and draft-probability writes, estimated 0.1-0.3 ms per step at 32 requests per
  rank). This is decode-side time, while the deployment is context-bound. The Total TPS/GPU effect is UNVERIFIED and
  probably small.

## (a) Does b690's built-in path support TRTLLM drafter + RS on an attention-DP disaggregated gen server?

### Unified (shared) draft KV

`tensorrt_llm/_torch/pyexecutor/_util.py`:

* `_should_unify_dflash_kv_cache` (2073-2082) places the drafter's layers in the target's KVCacheManagerV2 unless
  `_dflash_unify_blocker` (2139-2200) names a reason.
* The blockers are:
  * a drafter backend other than TRTLLM;
  * PP or CP above 1;
  * a target `attn_backend` other than TRTLLM;
  * lossy KV compression;
  * a manager class other than `KVCacheManagerV2`;
  * per-layer KV-head counts;
  * mixed draft windows.

  Attention DP is not among them. Our recipe has none of the others:
  * the D8 target requires TRTLLM attention (`D8/dispatch.py:915`);
  * our `kv_cache_manager_class` hook is inert on GB300 (REBASE_LOG (6));
  * the drafter's layers share one window.

In a disaggregated setup it is decided by `disagg_shares_draft_kv` (`tensorrt_llm/llmapi/llm_args.py:6035-6050`):
`TRTLLM_DISAGG_SHARED_DRAFT_KV` if set, otherwise on for a DFlash `AUTO`/`TRTLLM` backend.
`trtllm-serve disaggregated` sets the variable on every worker (`tensorrt_llm/commands/serve.py:2509-2517`, blocker at
`_shared_draft_kv_blocker`). It needs `speculative_config` in both sections with DFlash/DSpark and
`attention_backend` None/AUTO/TRTLLM.

### Startup refusals that force both roles to switch

* `_check_shared_draft_kv_request` (`_util.py:2105-2137`) raises if a TRTLLM drafter with a windowed draft runs on a
  disaggregated worker without `TRTLLM_DISAGG_SHARED_DRAFT_KV=1`.
* The transceiver rejects a ctx/gen pair whose draft-layer counts differ:
  * `PeerRegistrar.validate_draft_layers` (`tensorrt_llm/_torch/disaggregation/native/peer.py:206-222`);
  * called on the receive path at `native/transfer.py:3662`.

  So the ctx DEP4 servers must run the TRTLLM drafter too. They compute and store the prompt's drafter K/V into
  their pages: `_store_prefill_context` paged branch, `speculative/dflash.py:2885`.

### The old blanket refusal is gone

`disagg_dflash_error` (`llm_args.py:6052`) is no longer applied. See the comment at `llm_args.py:7124-7130`:
"the disagg_dflash_error refusal is dropped".

### Generation side of the built-in step

All in `speculative/dflash.py`:

* `DFlashSpecMetadata.prepare` seeds a new request's drafter length from its position under the unified cache
  (1312-1318). The drafter then attends the transferred pages.
* `_ctx_reuse_addressable` is on for the unified cache (2141).
* Attention-DP and CUDA-graph dummy rows share the dummy slot, which every step empties:
  * `_advance_ctx_len` docstring at 2504;
  * the prepare mapping at 1332-1343 sends a gen row with the ADP dummy id to the dummy slot.
* The unified-cache allocation check runs on the device (2650).

### Rejection sampling under attention DP

* Allowed: see `llm_args.py:7017-7022`, "Attention DP is supported: each rank holds full-vocab draft logits ...
  is_all_greedy_sample is group-synchronized". DFlash is on the RS whitelist (comment at `llm_args.py:7105`).
* The group sync is `ModelRunner._sync_group_all_greedy_sample` (`pyexecutor/engine/runners/decoder/runner.py:2924`).
  It is gated on `enable_lm_head_tp_in_adp`, which our gen sets.
* Acceptance goes to `_accept_draft_tokens` (`speculative/interface.py:2185`), then to the rejection path when
  `use_rejection_sampling and not is_all_greedy_sample` (`interface.py:2613-2619`, 2621-).
* Forced acceptance is applied after RS (`interface.py:2798`). With forcing on, RS first copies the draft tokens into
  the accepted row (2788-2793). The measured acceptance length therefore stays the forced 3.05 on both sides.
* DFlash 2 drafts ancestrally when `wants_advanced_draft_sampling` (`dflash.py:3209`), via `_sample_dflash2_block`
  (3366-). That function writes each step's proposal into `draft_probs`.

### What is UNVERIFIED for our deployment

1. **D8 with draft layers in the same manager.** The D8 kernels address pools through the standard metadata
   (`kv_cache_block_offsets`, `host_kv_cache_pool_mapping`, `layer_offsets`), so extra draft pools should be invisible
   to them. Examples:
   * `D8/kernels/context_gen_fmha/library.py:96`;
   * `D8/kernels/prep_append_fold/layer.py:145`;
   * `D8/kernels/global_decode_splitkv/decode.py:135`.

   No D8 code mentions draft layers (grep). A ctx DEP4 -> gen DEP16 smoke with the KV digest (X7) must show both the
   target pages and the drafter pages intact.
2. **Our transport levers carrying draft layers.**
   * Ours: bounce JIT receive grant and send stream (X1).
   * b690's: `writers_split_layers` gate (kept in merge (8)).

   Attention DP holds every KV head on every rank, so no head reshard is involved. The fan-in is still UNVERIFIED.
3. **The Mooncake store connector on the ctx role with draft layer groups in the manager.**
   * `connectors/kv_cache_layout.py:202-232` builds per-layer-group views. It has no notion of draft layers.
   * A reused prefix whose drafter pages are not saved or restored costs acceptance only, not correctness. Natural
     acceptance must still be checked.
4. **The target LM head under ADP + `enable_lm_head_tp_in_adp` for sampled batches.** RS needs every rank's
   full-vocab target logits for its own rows. Check what D8's head returns there (D8 `head.py`).
5. **Memory.** Shared draft pages cost KV capacity on both roles (drafter: 5 layers, 8 KV heads of 128, BF16, window
   2,048: about 20 KB per token, about 40 MB per request at the full window). On top of that comes the RS
   `draft_probs` buffer (`interface.py:967`): (requests + 1) x 7 x 202,048 FP32, about 0.19 GB per rank at 32 requests.

## (b) Which gen levers assume the VANILLA drafter or argmax / exact-match verification

Recipe gen list: `MUSESPARK_OPEN_DEP8_GEN_LEVERS` at line 336 of our recipe.

| lever | in the aligned mode (TRTLLM drafter, RS, T = 1.0) | evidence | to make it compatible |
|---|---|---|---|
| `drafter_arena_inplace` | inert: the paged arena has no window shift; the engine logs "installed but the arena is not windowed" | `dflash.py:2160-2166` (only the dense branch allocates in place) | nothing to fold: paged pages never shift. Drop it |
| `drafter_window_attention` | **refused at post-load** ("not VANILLA"): the recipe would not start | `D8/kernels/drafter_window_attention/__init__.py:116-117` | a paged variant calling the TEP `dflash_window_attention(_wide)` with b690's new `page_table` argument (~1 day + its float64 error gate). Drop it |
| `verify_fold` | declines every step: (1) `_fold_arena_ok` needs the dense arena without block tables (`D8/kernels/step_fold/__init__.py:274`); (2) it hooks `_sample_and_accept_draft_tokens_base`, which a sampled RS batch never reaches | as left | (1) the paged store indices (column bound from `_ctx_block_counts[rows] * page`, keys = batch rows, `_store_context_kv_paged`, the unified allocation check); (2) an "accepted given" mode after the built-in rejection sampler, as b690's sm103 TEP `kernels/verify_fold/fold.py:340-380` (`rejection_fold`, `ACCEPTED_GIVEN`) does. ~1-2 days + GB300 cells |
| `store_fold` | declines (`_store_fold_takes` needs the in-place dense arena, `step_fold/__init__.py:624`); on b690 also gated off until its kernel change is validated | `gen_levers.STORE_FOLD_VALIDATED_ENV` | no paged counterpart (the paged store is FlashInfer's append). Drop it |
| `path_walk_tail` | never engages under RS at T = 1.0: it requires `not wants_advanced_draft_sampling` (`step_fold/__init__.py:659`); drafting goes through `_sample_dflash2_block` | as left | a sampled walk: b690's sm103 TEP `ops/spec/draft_path_sample.py` (bitwise the built-in `_sample_dflash2_block`, `ARCHS={SM_103}` at :54), called from D8 like `draft_path_walk_tail` (~1 day + validation) |
| Option A (`TRTLLM_DFLASH_DISAGG_STATE`) | every install fails; the pool is never allocated for a paged arena ("only the dense (VANILLA) context arena can be transferred") | `dflash.py:2181-2189` | unnecessary, see (c). Unset it |
| `drafter_topk_fused`, `drafter_logit_fold`, `drafter_topk_v2` | agnostic: `_dflash2_global_top_k` feeds both the greedy selector and `_sample_dflash2_block` (`dflash.py:3533`); bitwise `torch.topk` of b690's transformed logits; the drafter head is full-vocabulary under ADP | `ops/spec/vocab_topk*.py` tests | keep; re-run the ops' GB300 cells (the table now comes from b690's one-pass soft cap) |
| `drafter_ctx_hoist` | agnostic: the hoisted projection and K/V feed `_store_step_context`, which stores to the paged pool too | `dflash.py` `_launch_ctx_hoist` / `_store_step_context(hoisted=...)` | keep; a GPU A/B on the paged unified path first (only the dense path was tested) |
| `drafter_conv_fused`, all target-side levers (`global_verify_split_kv`, a2a, router, `prep_append_fold`, `step_staging`, `gen_pad_route`, `dense_lt_algos`, memory levers) | not on the verification path | - | keep. `softcap_fused` is redundant on b690 (`MuseSparkOpenLogitsProcessor.forward` is already the one-pass soft cap); RS reads the same logits either way |

Each declining lever runs the built-in method on the steps it does not take, so naming one is harmless but wasted.
`gen_levers.aligned_mode_notes` logs one WARNING listing them when `attention_backend` is not VANILLA or
`use_rejection_sampling` is set. It changes nothing.

## (c) Does Option A become unnecessary with b690's shared draft KV under TRTLLM?

Yes. Option A ships the dense VANILLA arena (window, length, base) beside the KV because the VANILLA drafter's context
lives in worker-local buffers. Under the TRTLLM drafter with `TRTLLM_DISAGG_SHARED_DRAFT_KV=1`:

* the drafter's prompt K/V are pages of the target's KVCacheManagerV2;
* the ctx server writes them during prefill (`dflash.py:2885`);
* the transceiver moves them with the target pages (draft layers paired by `validate_draft_layers`);
* the gen worker seeds the drafter length from the request position (`dflash.py:1312-1318`).

Nothing is left for Option A to carry. It must also be **off**: `ensure_pool` is skipped for a paged arena, and every
generation install then logs "install FAILED". With Option A off, the served-length follow is off as well (b690's
behaviour); it only matters for the dense windowed arena anyway.

One residual difference, UNVERIFIED and affecting natural acceptance only: with shared paged draft KV, a request
whose uncached suffix is shorter than the drafter window reuses its cached prefix's drafter pages. The VANILLA arena
holds only the tokens computed on the ctx server.

## (d) Lowest-risk path to an aligned DEP gen, and its cost

### Configuration (both roles unless noted)

* `speculative_config.attention_backend: TRTLLM`. On gen also `use_rejection_sampling: true`, as the competitor does
  (its TEP4 ctx crashed in warmup with RS, benchmarking commit 401124c8).
* `TRTLLM_DISAGG_SHARED_DRAFT_KV=1` on every worker. Required; our launcher may not go through
  `trtllm-serve disaggregated`'s auto-set.
* Unset `TRTLLM_DFLASH_DISAGG_STATE` and `TRTLLM_DFLASH_DISAGG_STATE_SLOTS`.
* Keep `TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=3.05` identical to the competitor's.
* `TRTLLM_DFLASH_WINDOWED_CTX_ARENA` does not matter for a paged drafter. The competitor sets it; keep it for parity.
* Gen levers: remove `drafter_arena_inplace`, `drafter_window_attention` (it would refuse), `verify_fold`,
  `store_fold` and `path_walk_tail`. Keep the rest.

### Validation ladder

Each step must pass before the next:

1. 1 ctx DEP4 + 1 gen DEP16 smoke, KV digest on (`TRTLLM_DISAGG_KV_DIGEST_DIR`):
   * target and drafter pages bitwise across the transfer;
   * no `validate_draft_layers` refusal;
   * no `_check_block_within_allocation` trap. It traps on the device if a drafter block leaves its pages, for
     example an attention-DP dummy without pages.
2. Natural acceptance (forced acceptance off) at T = 0 and T = 1 against the aggregated reference
   (`tests/integration/defs/accuracy/references/acceptance_length.yaml`), with the Mooncake store on the ctx role.
   This covers UNVERIFIED item 3: prefixes restored from the store must carry their drafter pages.
3. GSM8K / GPQA twin without forced acceptance, as the competitor's accuracy twins do.
4. E2E A/B against the current VANILLA recipe at c840.

### Cost estimate

* **Lost drafter folds.** From the levers' own lab numbers (gen_levers docstrings): `path_walk_tail` 178 us per step
  on the critical path (36 launches), `verify_fold` ~57 launches, `store_fold` ~0.10 ms per step. Plus the drafter
  window attention speed-up, for which no isolated number is recorded. Together roughly 0.3-0.5 ms per verify step
  (UNVERIFIED sum). `drafter_arena_inplace` costs nothing to lose: the paged arena does not shift windows.
* **Rejection-sampling work per step**, at 32 requests per rank, K = 7, V = 202,048, all UNVERIFIED:
  * target probabilities over 256 x V FP32: ~0.2 GB read + written;
  * `draft_probs` zero-fill and proposal scatter: ~0.18 GB;
  * the RS kernel reads both back;
  * total about 0.6-0.8 GB of HBM traffic, ~0.1 ms at GB300 bandwidth. Plus the ancestral candidate sampling.

  The competitor offsets this on TEP with fused kernels (`sm_103__tep/ops/spec/draft_path_sample.py`,
  `sm_107__tep/kernels/rs_sampler`); none runs on our DEP target.
* **Gained back:** Option A's staging copies on ctx and gen, and its fabric staging pool (64 slots).
* **Total.** The deployment is context-bound (ctx busy ~99 %), so decode-side time shows up in Total TPS/GPU only
  where the gen server's headroom ends (UNVERIFIED margin). Shared draft pages also take KV capacity on the ctx role
  (item 5), which could matter more there than the decode-side time.

### Making it fast again later

Each item is an option, needs GB300 validation, and is listed in (b):

* the paged + RS `verify_fold` (the TEP's `ACCEPTED_GIVEN` design);
* a sampled walk (the TEP's `draft_path_sample`);
* a paged `drafter_window_attention`.

## Implemented here

* `gen_levers.aligned_mode_notes` (log-only), called from `construct_gen_levers` and `install_step_folds`.
* The dflash.py port keeps every b690 path that the aligned mode uses unchanged when our switches are unset (see
  REBASE_LOG "dflash.py and drafter levers").
* Nothing in the recipe was changed: the aligned recipe is a decision for the benchmark owner.
