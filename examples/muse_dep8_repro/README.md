# GB300 mainline: combo7 (`minma/muse-spark-gb300`, tag `gb300-combo7`)

This branch is the Muse Spark DEP8 + DEP8 disaggregated target on GB300 (sm_103) in its validated "combo7" state. The tag `gb300-combo7` is the branch tip.

- **Base image:** `fc6d7acc84` (the TensorRT-LLM build the served image carries). The branch is a partial overlay of that tree: only the files listed below differ from it, everything else is the unchanged upstream / image file.
- **Mounted engine libraries:** the three libraries of `engine/full_v1` (OCI `cache/engine_full_v1`): the image fc6d7acc84 source rebuilt with the E4 and E5 patches only (E4: int32 LlmRequest build in the nanobind bindings, switch `TLLM_INT32_REQUEST_BUILD=1`; E5: KV cache manager v2 `mergeEvents` may drop completed events, switch `TRTLLM_KVCM2_MERGE_SKIP_COMPLETED=1`). The E1/E2 patch described below is NOT part of these libraries (it is inert under the DFlash drafter and was dropped). sha256: `libtensorrt_llm.so` 628928b97dace6477b7521fafef6ea911a2bb9c58b69df5a3e8a0ff4dc3a152d (image + E5), `libth_common.so` 618554c3d89c46c67de785d7e4217e80554e749e393728ff2cb16f2b3e0501d8 (identical to the image), `bindings.cpython-312-aarch64-linux-gnu.so` b24f35d9b7f6adba44ed470fc07769813e94dbcf26ecf6a1c0dab658354ffc4f (image + E4). The patch files are `PATCH_E4.diff` (sha256 36da66ad...) and `PATCH_E5.diff` (sha256 5a1957be...) in that directory; their sources are not in this repository. The same hashes appear in the e2e render headers (checked on the OCI files, 2026-11-14).
- **Validation of combo7 (strict gates + AgentX E2E):** 77.2k Total TPS/GPU, 1.19x the colleague TEP baseline (pareto7), same lossless settings (FP8 KV, no SSD, no KV compression).
- **Lineage:** one squash commit on top of the previous mainline tip (`3eeef36e10`, dev tag `v2s8main-full4`, replayed as `v2tree-v2s8main-full4`). The squash holds the exact difference from dev `v2s8main-full4` to dev commit `c986aa45076a` (combo7): 92 files added, 122 changed, 14 removed. In short: the GB300 mainline levers and the combo1..combo7 merges (ctx and gen levers, Mooncake store loader / evictor changes, scheduler and connector changes), and the removal in combo7 of the lossy dep8 levers, the NVFP4 cold-page KV compression port, and several experimental scheduler / ADP / bounce knobs. Removed files are removed on this branch too (including `devtree/NOTES.md`). A second commit updates this README and the two maps; `COMMIT_MAP.tsv` records dev `c986aa45076a` -> the squash commit.
- **Tags:** `gb300-combo7` is the squash plus the first README commit (284663231a, unchanged). `gb300-combo7-r1` (9a5dcfb41c) was pushed by mistake on a commit whose tree equals `gb300-combo7` (no README change); it is kept as is because tags are never moved. `gb300-combo7-r2` is the commit with the engine-libs correction and the first How-to-run section; `gb300-combo7-r3` (the branch tip) adds the verified configuration of record (code identical to `gb300-combo7`; only this file changed).
- **File layout and verification:** same path rule as the earlier appends: dev-tree paths under `tensorrt_llm/` and `tests/` keep their path, every other dev-tree path lives under `devtree/`. Every file of the dev tree at combo7 (877 files) is present here with the same blob id and mode; the dev export's `.tree_commit` marker is not a source file and is not included.
- Absolute cluster paths remain only where earlier pushes already carried them (engine build scripts / README) and in a few test fixtures that read local calibration files; they are inert outside the original cluster.

# Muse Spark Open DEP8 (modeling_v2, sm_107) — reproduction notes

This branch carries the DEP8 (attention-DP 8 + EP8) `modeling_v2` target for Muse Spark Open 816B-A42B NVFP4 on
Vera Rubin (sm_107), the engine edits it needs, and the disaggregated-serving levers used by the AgentX E2E runs of
2026-11-07. It is a faithful replay of a small development repository ("dev tree") onto its TensorRT-LLM base.

## Base

* `fc6d7acc846ab73871ac22323899d5a20d7ce629` (2026-10-27, "[None][fix] modeling_v2 musespark_open tep: draft head
  transform tables follow the drafter, warn on built-in steps"), the head of PR #21143 and the source commit of the
  container image the runs used. Nothing here is rebased onto a newer `main`.

## How the history was made

The dev tree tracked only the paths it changed (the `modeling_v2` package, its unit tests, the engine files it edits,
the pytest harness), starting from byte-identical copies of fc6d's files (dev-tree root `caf402a`). Every dev-tree
commit was replayed path-preserving: its tree is fc6d's tree with every dev-tree path set to the dev-tree blob, and
the root's paths the commit no longer has removed (one: the sm_103 TEP `ops/attention/preattn_prep.py`, moved to the
catalog). Merges are kept; author, committer, dates and messages are unchanged; the two commits whose replayed tree
equals their parent's (byte-identical "pristine copy" commits) are dropped. Dev-tree files outside `tensorrt_llm/`
and `tests/` (the lab notebook `NOTES.md`, `INTENDED_PATHS`, `INTENDED_ENGINE_PATHS`, the E1/E2 build package
`engine/cpp_e1e2/`, the dev tree's `.gitignore`) are kept, unchanged, under `devtree/` in this directory.

Verification: for every dev-tree branch tip and tag, every file of the dev-tree commit is present in the replayed
commit with the identical blob id and mode (`v2s8fin-g`: 726 / 726), and the replayed tree differs from fc6d in
nothing else. `COMMIT_MAP.tsv` maps every dev-tree commit to its replayed commit; `TAG_MAP.tsv` maps the dev-tree
tags (pushed as `v2tree-<tag>`).

## What the runs used

* **Code (runs of 2026-11-07)**: dev-tree tag `v2s8fin-g` (= tip of dev-tree branch `s8fin`, `6eee02d`) = the replayed
  commit tagged `v2tree-v2s8fin-g` on this branch. The two commits after it add only the E1/E2 C++ source and this
  directory; the commits after those are the `s8main` append (next section).
* **Image**: `tensorrt-llm-musespark-open-mso-hcv3midc-clean-fc6d7acc84-sm103-sm107-aarch64.sqsh`, sha256
  `03fe19110ca3962ff67e4401f3187e8dda05e66b7e4ac4612a7a7929f5615f06` (TensorRT-LLM wheel 1.4.0a0 built from fc6d7acc84;
  NVIDIA PyTorch container 26.09, CUDA 13.4, flashinfer 0.6.18). The runs used it unchanged, read-only.
* **Overlay** (bind mounts over the image's installed package, all read-only):
  * the branch's `tensorrt_llm/_torch/_experimental/modeling_v2/` package over
    `/usr/local/lib/python3.12/dist-packages/tensorrt_llm/_torch/_experimental/modeling_v2/`;
  * each engine file listed in `devtree/INTENDED_ENGINE_PATHS` (16 files: `pyexecutor/{runtime_hooks,py_executor,_util}.py`,
    `scheduler/{scheduler_v2,adp_router}.py`, `attention/backends/fmha/flashinfer_trtllm_gen.py`, `speculative/dflash.py`,
    `disaggregation/{transceiver,native/transfer,native/messenger,native/bounce/{config,core,impl,gather_scatter}}.py`,
    the NVFP4 cold-page `nvfp4_quantization.py`, `llmapi/llm_args.py`) over the same path under `dist-packages/`;
  * the two rebuilt libraries (E1/E2, below) over `dist-packages/tensorrt_llm/libs/{libtensorrt_llm.so,libth_common.so}`
    (both or neither: the Python side refuses a half-mounted pair);
  * the model at `/model`, the DFlash 2 drafter at `/dflash2`.
* **Configs**: one srt-slurm `config.yaml` per run, at `R/runs/<arm>/<job>/config.yaml` in the campaign's research
  root (e.g. arm `dep8v2s8fing70_dis_d1s_p1d1_c312_spx`, job 985712; arm `dep8v2s8fing70_dis_d1x_p1d1_c312_xdr`). Each
  holds the mounts above (its overlay is an export of the tree at the arm's tag), the env and the engine YAML of both
  roles. The `v2s8fin-g` disagg row: ctx `max_num_tokens` 12288, equal-cost chunking
  (`TLLM_V2_CTX_COST_KV_OFFSET=105000`, `TLLM_V2_CTX_COST_KV_DEPTH_THRESHOLD=66000`), `TRTLLM_KV_BOUNCE_DIRECTION=send`,
  `TRTLLM_KV_BOUNCE_SEND_STREAM_NONBLOCKING=1`, `MUSESPARK_OPEN_DEP8_LOSSY_LEVERS=context_mxfp8_dense,l061_experts_nvfp4`;
  gen `TRTLLM_KV_BOUNCE_DIRECTION=recv`, `TRTLLM_KV_BOUNCE_JIT=1`,
  `MUSESPARK_OPEN_DEP8_GEN_LEVERS=global_verify_split_kv,a2a_verify_256,drafter_arena_inplace,prep_rows,route_fused,drafter_conv_fused,free_stale_attn_scales,drafter_topk_fused`,
  `MUSESPARK_OPEN_DEP8_LOSSY_LEVERS=l061_experts_nvfp4,decode_qkv_mxfp8,gen_qkv_mxfp8_only`; both roles
  `TRTLLM_DFLASH_DISAGG_STATE=1` (Option A), `kv_cache_bounce_size_mb` 9216, DFlash k=7 from `/dflash2`,
  `modeling_v2: require`. Every lever is off unless its variable names it.

## The s8main append (2026-11-07, fast-forward)

The dev tree's one integration line is now branch `s8main`. Its first tag, `v2s8main-a` (`2dc74c1`), is replayed here by the
same rule as `v2tree-v2s8main-a`, appended on top of this directory's first commit (a fast-forward of this branch).
`v2s8main-a` = `v2s8fin-g`
+ `v2s8fin-h` (F1 depth-aware first-chunk gate, `TLLM_V2_CTX_DEPTH_GATE`, default off)
+ `v2s8tep-b` (TP-additive KV digest, debug only; with `v2s8tep-a`: KV bounce just-in-time grant for a TP head-split fan-in,
`TRTLLM_KV_BOUNCE_JIT_HEAD_FANIN`, default off)
+ the `drafter_tp8` LoRA-attribute fix (`v2s8gvb-d`)
+ removal of three levers that were measured dead or withdrawn (`vocab_parallel_embed`, `softcap_fused`, the `kv_prefix`
router placement; `scheduler/adp_router.py` is the image's file again)
+ lossy-lever knobs that refuse without their lever, three unused imports, and lab-notebook updates.

Verification of the append: every file of dev-tree `v2s8main-a` (725) is present in `v2tree-v2s8main-a` with the identical
blob id and mode, and the paths the append changes on this branch are exactly the (mapped) paths dev-tree `v2s8fin-g`..`v2s8main-a`
changes (24); `COMMIT_MAP.tsv` / `TAG_MAP.tsv` carry the new rows.

Its gate (pre-registered): tree_check; the full lab suite of the earlier tags; static code-object identity of the
served export vs `v2s8fin-g`; and a fixed-input dynamic identity check under the headline environment (lever entry
points, V2 scheduler decisions, router decisions, served Triton op outputs). It is code identity, not a served
measurement: a deployment that first adopts it runs its own smoke (KV digest) first.

Headline arms from 2026-11-07 17:10 on run every lossy feature OFF (`MUSESPARK_OPEN_DEP8_LOSSY_LEVERS` empty on both
roles, no NVFP4 cold-page codec), with the same gen levers as above. The lossy levers stay in the code, default off,
for diagnostics.

## The v2s8main-full4 append (2026-11-08, fast-forward)

Dev-tree `s8main` tag `v2s8main-full4` (`3ebf196`) is replayed by the same rule as the earlier appends; 32 new replayed commits. The replayed commit carries the tag `v2tree-v2s8main-full4`.

What `v2s8main-full4` adds to `v2s8main-full3`, with every liveness fix on by default in code:
- **Page-budgeted context admission (F1) and over-bound starts within the budget (F4).** Scheduler admission is bounded by free GPU pages when no KV tier sits below the GPU.
- **Generation admission headroom.** A new generation request is admitted only if its growth reserve fits.
- **Permanent attention-DP padding reserve (F2-d).** It is allocated once and used by the pad dummy.
- **Release paths outside the can_queue veto (F3) and copy-on-save for the Mooncake store.** Copy-on-save is a default-off knob that the full4 profile turns on.
- **Two small fixes found by the gates.** Both use defensive reads for executors built without `__init__` in test harnesses.

Its gate was one pre-registered combined lab gate on the tip, with amendments: a re-run after two heads were fixed, then a re-run on a different partition after an environment hang. It covered the same items as the previous append. A separate gate on the F3 fix had to pass as well.

Disclosed, not part of the gate's scope:
- Three image tests in `test_send_kv_async_split.py` fail on the tree since `v2s8main-full`. A stub in the test lacks attributes that a real executor and request always have, so serving is not affected. The fix lands in the next append.
- Fifteen `test_resource_manager.py` setup errors occur on the stock image as well (a missing helper script in the container).

Verification: all 799 dev-tree files of `v2s8main-full4` are blob- and mode-identical in `v2tree-v2s8main-full4`.

## The v2s8main-full3 append (2026-11-08, fast-forward)

Dev-tree `s8main` tag `v2s8main-full3` (`6732059`) is replayed by the same rule as the earlier appends; 10 new replayed commits. The replayed commit carries the tag `v2tree-v2s8main-full3`.

What `v2s8main-full3` adds to `v2s8main-full2`:
- **Connector host-path bundle.** It is always on, with identity tests against the replaced code. It adds the image's `kv_cache_manager_v2.py` as an engine-path file, then edits it.
- **`prep_vec`.** A default-off ctx/gen lever: vectorized pre-attention prep, with its band table.
- **`softcap_fused`.** A default-off gen lever, restored with bitwise cells at every verify row count.

Its gate, one pre-registered combined lab gate on the tip, covered:
- the same items as the previous append;
- the 4-rank MPI lane from the start;
- a new-test-file list identical to what the gate adds to its focused suite.

Verification: all 792 dev-tree files of `v2s8main-full3` are blob- and mode-identical in `v2tree-v2s8main-full3`.

## The v2s8main-full2 append (2026-11-08, fast-forward)

Dev-tree `s8main` tag `v2s8main-full2` (`f6bea04`) is replayed by the same rule as the earlier appends; 23 new replayed commits. The replayed commit carries the tag `v2tree-v2s8main-full2`.

What `v2s8main-full2` adds to `v2s8main-full`:
- the ctx kernel bundle (`MUSESPARK_OPEN_DEP8_CTX_LEVERS`: `bf16_expert_tactics`, `finalize_c14`, `fuse_regbal`);
- the gen levers `kv_balanced_adp` and `vocab_parallel_embed`, the latter with fixed BF16 MNNVL typing;
- aged-first context admission (`TRTLLM_SCHED_CTX_AGED_FIRST`);
- for the Mooncake store save path:
  - pages refreshed at emit (`TRTLLM_MOONCAKE_STORE_SAVE_REFRESH_AT_EMIT`), which fixes stale page indices after a commit-time rebase;
  - a rebase detector;
  - test-only byte-path digests;
  - N save threads, lease-aware endpoint GC and a numpy region layout;
- the DFlash drafter-state unbound TTL, max(300 s, transfer timeout + 60 s).

Every lever is default off. The TTL fix is the exception: it is default on and identical in normal operation. The served candidate's knobs live in an env profile outside this repository. The engine libraries are unchanged from `v2s8main-full`.

Its gate, one combined lab gate on the tip, covered the same items as the previous append, plus one 4-rank MPI lane for the vocab-parallel embedding. The gate was pre-registered.

Verification: all 788 dev-tree files of `v2s8main-full2` are blob- and mode-identical in `v2tree-v2s8main-full2`.

## The v2s8main-full append (2026-11-08, fast-forward)

Dev-tree `s8main` tag `v2s8main-full` (`0f62b29`) is replayed by the same rule. The replayed commit carries the tag
`v2tree-v2s8main-full` (31 new replayed commits). `v2s8main-full` = `v2s8main-a`
+ Mooncake store under attention DP with opt-in pool-aware ADP routing (`v2s8mc-a`), plus the connector-save crash guard (`v2s8mc-b`, on by default, connector save path only)
+ async onboard for context admission (`v2s8ceo-a`, `MUSESPARK_OPEN_DEP8_CTX_ASYNC_ONBOARD`)
+ the dynamic equal-cost budget (`TLLM_V2_CTX_COST_DYNAMIC`) and its hook fix `cff496f`
+ light ADP broadcast `TLLM_ADP_LIGHT_BROADCAST`, the ADP error-vote int64 gate `TLLM_ADP_ERROR_VOTE_GATE`, compute-stream
  priority `TLLM_COMPUTE_STREAM_PRIORITY`, and the gen levers `router_pool_overlap_512` / `expert_tactic_rows`
+ refusal backoff `MUSESPARK_OPEN_DEP8_CTX_REFUSAL_BACKOFF`
+ ADP router per-round caps and remaining-work routing (`TLLM_ADP_NEW_REQ_CAP_PER_RANK`, `TLLM_ADP_NEW_CLAIM_CAP_PER_RANK`,
  `TLLM_ADP_ROUTE_BY_REMAINING`, `TLLM_ADP_ROUTE_COST_K`)
+ Mooncake store one lookup per request and batched staging copies (`TRTLLM_MOONCAKE_STORE_LOOKUP_CACHE`, `..._BATCHED_COPIES`)
+ the Python half of engine edit E4, the int32 request build (`TLLM_INT32_REQUEST_BUILD`). It needs the E4 bindings and keeps the list build unless every rank passes a startup probe.

Every lever is default off in code. The served candidate turns a subset on through an env profile kept outside this
repository. The C++ halves of E4 (nanobind request build) and E5 (KVCM v2 `mergeEvents` skips completed events,
`TLLM_KVCM2_MERGE_SKIP_COMPLETED`) are library builds outside this branch.

Its gate (pre-registered, one combined lab gate on the tip) covered:
- code-object provenance of every merge;
- tree_check;
- the full lab suite, with 0 new failures against the image baseline;
- the focused lever suites, with every new test file run and none skipped;
- knob-on lanes;
- real-MPI op checks;
- lanes with the E4+E5 libraries mounted;
- dynamic identity against `v2s8main-a` with knobs unset (lever entry points, V2 scheduler decisions, ADP router against the image's router, served ops).

Verification of the append: all 770 files of dev-tree `v2s8main-full` are present in `v2tree-v2s8main-full` with the same blob id and mode.

## How to run (GB300; everything not verified here is marked)

- **Image:** `tensorrt-llm-musespark-open-mso-hcv3midc-clean-fc6d7acc84-sm103-sm107-aarch64.sqsh` (fc6d7acc84, aarch64, sm103 + sm107).
- **Engine libraries:** mount the three `engine/full_v1` files read-only over the image's `/usr/local/lib/python3.12/dist-packages/tensorrt_llm/libs/libtensorrt_llm.so`, `.../libs/libth_common.so` and `.../tensorrt_llm/bindings.cpython-312-aarch64-linux-gnu.so` (sha256 above).
- **Code mount rule:** over the image's installed package `/usr/local/lib/python3.12/dist-packages/tensorrt_llm/`, mount read-only (a) the package directory `tensorrt_llm/_torch/_experimental/modeling_v2` of this branch and (b) each of the 38 files listed in `devtree/INTENDED_ENGINE_PATHS` at its own path (individual file mounts). Nothing else under `tensorrt_llm/` is replaced. Tests are not mounted.
- **Configuration of record for the combo7 number:** the two E2E runs of recipes `sysr20ec7da_c420` (arm `dep8v2s8mainfullfinalb_dis_sysr20ec7da_p2d1_c420_gb300`, job 1868596) and `sysr20ec7db_c420` (job 1869109, a late resubmit of 1868607). Both mount the combo7 code export (dev commit c986aa4, equal to the code of this branch) and the `engine/full_v1` libraries. Result (aiperf): Total TPS/GPU 77,057 (7da) and 77,357 (7db), mean 77,207; TTFT p90 5.94 / 5.64 s; control W7 (recipe `sysr20ec6v4w_c420`, job 1868599, combo6 code cf245c4) 77,411. The two combo7 run configs are identical after name/job normalisation. The renders were cloned from `sysr20ec6v4w_c420` with only the code path changed. The rendered yaml files live in the cluster work area under `configs/`; each run's own `config.yaml` is under `runs/<arm>/<job>/`. The two numbers, TTFT, job ids and the W7 control come from the run owner's report and were not re-derived here.
- **Knob table.** Checked against the run's own `config.yaml` (job 1868596) on 2026-11-14, except where marked:

| item | value |
|---|---|
| model / image | `muse-spark-open-816b-a42b` NVFP4 (hf-4239e4d_orig), mounted at `/model`; DFlash drafter at `/dflash2`; the image above |
| topology | disaggregated, 24 GPUs, GB300 (4 GPUs/node): prefill 2 workers x 8 GPUs (4 nodes), decode 1 worker x 8 GPUs (2 nodes); attention DP, TP 8 / EP 8, MoE backend TRTLLM |
| prefill engine | max_batch_size 24, max_num_tokens 8192, chunked prefill, no CUDA graphs, KV manager v2, FP8 KV, free_gpu_memory_fraction 0.7, pool_ratio [0.2, 0.8], block reuse all_reusable (swa_endpoint_rewind_tokens 1024), host_cache_size 0, DFlash max_draft_len 7 |
| decode engine | max_batch_size 32, max_num_tokens 256, CUDA graphs batch sizes 1..32 with padding, KV manager v2, FP8 KV, free_gpu_memory_fraction 0.98, pool_ratio [0.05, 0.95], no block reuse, host_cache_size 0, DFlash max_draft_len 7 |
| prefill scheduling | TLLM_ADP_CTX_LATE_BIND=5, TLLM_ADP_ROUTE_BY_REMAINING=1 (ROUTE_COST_K 92000), TLLM_ADP_LIGHT_BROADCAST=1, TLLM_ADP_NEW_REQ_CAP_PER_RANK=1, TLLM_V2_CTX_COST_DYNAMIC=1 (KV_OFFSET 600000, KV_DEPTH_THRESHOLD 66000), TRTLLM_SCHED_BIND_PREFETCH=1, CONNECTOR_AWARE_ESTIMATE=1, CTX_AGED_FIRST=1 (PASSES 3), CTX_PAGE_BACKOFF_PASSES=8, MAX_STARTED_CTX=6, STARTED_CTX_SHARE=0.25, PREFILL_DECODE_INTERVAL=7, SHORTEST_PREFILL_FIRST=1, TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=3.05 (also set on decode) |
| decode routing | TLLM_ADP_ROUTE_BY_HELD_KV=1, TLLM_ADP_LIGHT_BROADCAST=1 |
| KV host tier | TRTLLM_KV_HOST_TIER_COLLAPSE=1 and TRTLLM_KV_HOST_TIER_DROP_PAGE_CACHE=1 on both roles (host_cache_size is 0) |
| Mooncake store | shared store through an evictor address file and MOONCAKE_CONFIG_PATH, plus the TRTLLM_MOONCAKE_STORE_* knobs of the render (lookup cache, batched copies, copy-on-save 4 GiB, rebase detect, load split, window rewind tail 512 tokens, save dedupe, lease-aware endpoint GC). Evictor water marks 0.985 / 0.98 (master 0.995): taken from the run owner's report, not checked here |
| prefill ctx levers | `MUSESPARK_OPEN_DEP8_CTX_LEVERS` = finalize_c14, finalize_skip, ctx_cute_experts, prep_vec, prep_gate_inplace, router_tiles, router_tail_ctx, ctx_head_split, bf16_expert_tactics, context_mi_fmha, mi_head_split; its GEN_LEVERS = route_fused, free_replaced_drafter_head |
| decode levers | CTX_LEVERS = prep_vec; GEN_LEVERS (30) = global_verify_split_kv, a2a_verify_256, drafter_arena_inplace, prep_rows, route_fused, drafter_conv_fused, free_stale_attn_scales, drafter_topk_fused, router_pool_overlap_512, vocab_parallel_embed, drafter_window_attention, a2a_bf16_rows, router_fused_sum, dense_lt_algos, router_tail, router_staged, prep_append_fold, free_replaced_drafter_head, softcap_fused, sm103_expert_stack, a2a_dispatch_tok, a2a_dispatch_lean, verify_fold, path_walk_tail, store_fold, drafter_logit_fold, drafter_topk_v2, drafter_ctx_hoist, step_staging, gen_pad_route |
| load | aiperf, dataset `semianalysis_cc_traces_weka_062126`, concurrency 420, 3600 s window, seed 42, max context 1,048,576 |
| mounts (checked) | 3 engine libs + 39 code mounts (the modeling_v2 directory and 38 files) + small helper mounts (`/dflash2`, `/si_tools`, `/agentx_pool`, `/opt/aiperf`, `/e2e_ref`, a memory-diagnostic hook) |

The earlier "Configs" note about the combo6 render and the unverified source of the 77.2k number is superseded by this section. Tags: `gb300-combo7-r3` is the tip with this section (code identical to `gb300-combo7`).

## E1/E2 (C++ engine edit; historical, not mounted by combo7)

The commit "engine E1/E2" applies `devtree/engine/cpp_e1e2/PATCH.diff` (sha256 `3f9711a7...1c84`) to fc6d's
`cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/storage/config.cpp` (E1: `TRTLLM_KVCM2_KV_GROUP` co-located K/V
slot order) and `cpp/tensorrt_llm/thop/attentionOp.cpp` (E2: optional third column of `host_kv_cache_pool_mapping` =
per-layer K page offset, plus the ABI probe `torch.ops.trtllm.kv_pool_mapping_k_page_offset_abi`). The resulting
blobs equal the sources the served libraries were built from (`5730a828...` / `ddaa55c8...`). Inert unless the
`kv_slot_colocate` fast path requests it.

Served libraries (incremental `make tensorrt_llm th_common` in the image's build container and build tree; two
translation units recompile):

| file | sha256 |
|---|---|
| `libtensorrt_llm.so` | `f53a47f522f4c094848655a625d382a5335a266656f9965f965ff89538821e2b` |
| `libth_common.so` | `8f99381e577ca60ea44710813d1c5c7abd2884b5da1aa5b6ba9295baa391e8f0` |

The same build tree without the patch reproduced the image's libraries exactly (md5 `0fbbd77a4b7a8b9986b97dc2447bf939` /
`38d949a7b509065ed26a19c1e00d9dac`). A rebuild elsewhere is not expected to be byte-identical (different build tree);
check behavior with the unit tests and the boot lines in `devtree/engine/cpp_e1e2/README.md`.

## Other branches

The other branches of this repository were retired on 2026-11-14. Every one of them is preserved as a tag `archive/<original branch name>` pointing at its last commit (for example `archive/minma/muse-spark-11072026` is the previous mainline tip 3eeef36e10, and `archive/minma/muse-spark-11072026-tree/<branch>` are the dev-tree branches replayed the same way).

## Provenance of ported code

Most of the target is original work. Every piece, by class (OURS = written in this campaign; PUBLIC = taken from public
NVIDIA/TensorRT-LLM or a public project, adapted; UNPUBLISHED = ported from a colleague's development branches that were
not public as of 2026-11-07):

| class | what | where |
|---|---|---|
| OURS | the DEP8 target (`.../muse_spark_open_816b_a42b_nvfp4__sm_107__dep8/`: shell, dispatch, the fast paths, the gen / memory levers, the ops and kernels not listed below), the engine hooks (`RuntimeHooks.context_admission`, `kv_cache_manager_class`), E1/E2, the DFlash disagg drafter state (Option A), the KV digest hook (both digests), the started-context scheduler bound and share, the F1 depth gate, the kfix of the copied GQA decode kernel, the KV bounce JIT head-split fan-in, the prefix trace | this branch |
| PUBLIC | upstream dc753d7a64 (#20934); the cold-page part of b5ca9730 (#21377); the sm_107 TEP levers context_fp8_dense / decode_qkv_mxfp8 / L061 experts NVFP4 and `multi_request_split_kv` (#21754); the sm_103 TEP `dflash2_block_conv` and `preattn_prep` (in fc6d); equal-cost context chunking (5d9936ec3c / 27e91796bf / 60ce1133c1, PR #18528); flashinfer's CuTe-DSL `gqa_decode_paged` (copied with two changes); vendored TensorRT-LLM headers (fc6d) and CUTLASS headers (BSD-3-Clause) under `ops/moe/_prerouted/include` | this branch |
| UNPUBLISHED | the KV bounce levers `TRTLLM_KV_BOUNCE_SEND_STREAM_NONBLOCKING`, `TRTLLM_KV_BOUNCE_DIRECTION` and `TRTLLM_KV_BOUNCE_JIT` (commit messages name the sources) | this branch (unchanged by the s8main append, which adds only OURS code on top of them) |
| UNPUBLISHED | ports from a colleague's GLM-5.3 development branches, each default off: light ADP broadcast, the ADP error-vote int64 gate (62ed6c5faf), compute-stream priority (c0d9acac18), the int32 request build (845537877a), the per-rank new-request cap (54a2fa00c2) and remaining-work routing (2aa147c7aa); commit messages name the sources | this branch (the v2s8main-full append) |
| UNPUBLISHED | a vendored TEP target | branches `-tree/s8tep*` only (never merged into s8main) |
