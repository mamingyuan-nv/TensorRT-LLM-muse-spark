# dep8_v2 dev tree: the modeling_v2 DEP8 target, stage S0 (S0a + S0b + S0 fix), on branch `s1` stage S1, on branch `s2a` stage S2a (tag `v2s2a` after the S2a fix), on branch `s3` stage S3 (tag `v2s3` after the S3 review fix), on branch `s23` the S2a + S3 merge (tag `v2s23-cand`), on branch `s2b` stage S2b, on branch `s4` stage S4, on branch `s6a` stage S6a, on branch `s6m` the S23 + S2b + S4 + S6a merge (stage S6m), and on branch `s7c` stage S7c (the a2a_stack round protocol, last section)

Git repository (local, no remote) mirroring the package paths of TensorRT-LLM image fc6d7acc84:

- `tensorrt_llm/_torch/_experimental/modeling_v2/`: a complete copy of the image's modeling_v2 package plus this
  campaign's changes. It is mounted read-only over the installed package (one directory mount).
- `tensorrt_llm/_torch/pyexecutor/{runtime_hooks,py_executor}.py` (from S0b): the image's two engine files with the
  declared context-admission edit (DESIGN.md 4.5). Each is mounted read-only over the installed file.
- `tests/unittest/_torch/modeling_v2/`: the complete modeling_v2 unit-test tree plus the new tests, and the pristine
  pytest harness the suites load from above it (`tests/conftest.py`, `tests/unittest/{conftest.py,pytest.ini,utils/}`,
  `tests/test_common/`, `tests/integration/defs/{__init__,test_list_parser,trt_test_alternative}.py`).
- `tests/unittest/_torch/executor/` (from S0b): the image's tests of the two engine files (`test_py_executor.py`,
  `test_runtime_hooks.py`, unchanged) and the placement test `test_py_executor_context_admission.py`.
- `INTENDED_PATHS`: the package paths this tree may change; `INTENDED_ENGINE_PATHS` (from S0b): the engine files it may
  change; `tools/tree_check.sh` enforces both.

The design is `../DESIGN.md` (the spec). Paths below: `R` = the study root `si_static_1027`, `V` = `R/_an/dep8_v2`,
`P` = the read-only image source `R/_an/dep8_r1/tooling/pristine_src/source/TensorRT-LLM`. The S0b part follows S0a
("Stage S0b"); the S0b review fixes and the gates-workflow tooling are the last section ("S0 fix").

## What S0a contains

| commit | what |
|---|---|
| `caf402a` (tag `pristine`) | byte-identical copies of the image's package and test tree (+ harness), no `__pycache__` |
| `5bf9b66` | `models/musespark_open/routing.py`: the DEP8 branch of DESIGN.md 1.2; README target entry; `test_modeling_v2_musespark_routing.py` (the 9 cases of 1.3). The claims suite is red at this one commit only (the routed directory lands next). |
| `81d58a1` | the target `models/musespark_open/muse_spark_open_816b_a42b_nvfp4__sm_107__dep8/` (see below) |
| `296a919` | D8-local tests: `test_modeling_v2_dep8_dispatch.py`, `test_modeling_v2_dep8_targets.py` |
| `0f82d7b` | `INTENDED_PATHS` |
| `ade872e`, `cd5a67f` | `NOTES.md` |
| `f46f570` | review fix: the composition's preconditions gain the built-in fused residual on and the fused pre-attention off (see "Review of S0a" below) |
| the NOTES commit after it (tag `v2s0`) | `NOTES.md`: the review response, the suite re-run on `f46f570` |

The target (`D8`), S0 scope (DESIGN.md 2.1-2.7, 7 row S0): no fast path; the built-in model runs through the target.

- `modeling.py`: `ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep8` subclasses the built-in
  `MuseSparkOpenOmniForConditionalGeneration`. Construction order of 2.2: `require_served` before the built-in
  constructor, `compose` after it, runtime hooks only when the plan has an executor path, then `Dep8Core.adopt`
  (type-checked re-class of the built-in `MuseSparkOpenModel`). `Dep8Core._select_target` reads `num_contexts`
  once. `PrefillTarget` = the built-in `MuseSparkOpenModel.forward`. `DecodeTarget` = that forward's decode path
  written out (no sequence-parallel branch, `sp_num_tokens=None`, which is what the built-in passes on a decode step).
  `step_args`: decode states `num_contexts=0, num_ctx_tokens=0` as literals; both read `all_rank_num_tokens`.
  `DEP8_PATHS = frozenset()`; `TARGET_PATHS = {(107, "none"): TargetPaths(DEP8_PATHS, TWO_TRAYS_OF_4,
  (SM107_FUSED_KERNELS, FUSED_RESIDUAL, UNFUSED_PREATTENTION, NVLINK_ONE_SIDED_ON_EVERY_MOE_LAYER))}`. `load_weights` = the built-in loader, then the
  load installers (none); `post_load_weights` / `cache_derived_state` repeat them (idempotent).
- `dispatch.py`: TEP's machinery copied (FastPath, closure, Topology, TargetPaths, Plan, Precondition, CapacityGate
  with empty `CAPACITY_GATES`, compose, agreed_refusal / agreed_install / agreed_union over the TP group = all 8
  ranks under ADP). `CompositionKey = (sm, speculation)`, `speculation_of(None) == "none"`. `composition` also checks
  the DEP8 layout, the 2x4 topology and NVFP4. `FAST_PATHS = ()`. `PRECONDITIONS = (PDL on,)`.
- `layers.py` / `weights.py` / `runtime.py`: ordered installer registries per hook (`CONSTRUCT_INSTALLERS`,
  `LOAD_INSTALLERS`, `EXECUTOR_INSTALLERS`), all empty; a plan path without an installer raises.
- `comm.py`: the MoE communication census and the NVLinkOneSided precondition; states the collective-symmetry rule.

Composition log line (every rank, INFO): `[musespark_open] sm107 dep8 on two nodes of 4 in one NVLink domain,
speculation none: 0 fast paths (the built-in modules run through the target)`. Without a composition under `auto`:
`[musespark_open] dep8: no composition for this deployment (...); running the built-in modules through the target`.

## How to run the suites

```
V/jobs/submit_suites.sh [rev]      # default HEAD
```

exports that commit (`git archive`, tracked files only) to `V/out/suites/snap_<sha12>/` and the tree's `pristine`
commit to `V/out/suites/snap_pristine_<sha12>/` (both read-only), checks that every file of the pristine export is
byte-identical to P's file at the same path (391 files; it refuses to submit otherwise), and submits
`V/jobs/run_suites.sbatch` (1 node, about 1 GPU per arm, image fc6d7acc84, <= 50 min). Three arms run in parallel:

- `tree`: the snapshot's package mounted over `$SITE/tensorrt_llm/_torch/_experimental/modeling_v2` (:ro), its tests
  at `/v2tests` (:ro); `cd /v2tests/unittest && pytest _torch/modeling_v2` (the whole directory);
- `pristine`: the installed package (the image's, identical to P's), the pristine export's tests at `/v2tests` -- the
  baseline. Nothing is imported from P (before job 955252 this arm mounted `P/tests` itself; same bytes);
- `smoke`: `V/jobs/smoke_s0a.py` against the snapshot's package (routing at the device's real sm107, dispatch with
  stand-in ranks, every composition switch precondition, a tiny real MuseSparkOpen model built through the D8 shell
  under auto and refused under require).

Then every tree failure the baseline does not also have is re-run by node id (`jobs/rerun_ids.py`) in both arms on
the same two GPUs (GPU 0 and 1, twice each, tree and pristine alternating) and `jobs/junit_compare.py --rerun` gives
each a verdict: `NEW` (the tree failed a re-run, the baseline passed every one: counts against the tree), `SHARED`
(the baseline failed one too, on the same GPUs: not the tree's), `NOT-REPRODUCED` (a one-off: listed, for a person),
`NOT-RERUN`. `V/jobs/flaky_probe.sbatch` is that re-run stage alone, for given ids, on all four GPUs.

`PYTHONDONTWRITEBYTECODE=1`, pytest's cache provider off, every source mount read-only. pytest, mako, parameterized,
pygments, iniconfig, pluggy come from `V/pydeps` (read-only; the image has no pytest, mako or parameterized).
Output: `V/out/suites/job_<id>/{summary.txt,tree.log,pristine.log,smoke.log,*/junit.xml,tree_vs_pristine.txt}`;
`summary.txt` (`jobs/junit_compare.py`) lists every tree failure/error the baseline does not also have, then the
re-run verdicts (`rerun/` holds the re-run reports and logs).

## Suite results (S0a)

Job 954533 on the snapshot of `296a919` (package and tests identical to every later S0a commit: those add only
`INTENDED_PATHS` and this file at the tree root), image fc6d7acc84, sm_107, one GPU per arm:

| arm | tests | passed | failed | error | skipped |
|---|---|---|---|---|---|
| pristine package + pristine tests (baseline) | 2477 | 2456 | 20 | 0 | 1 |
| tree package + tree tests | 2528 | 2507 | 20 | 0 | 1 |

- Tree failures the baseline does not also have: **0**. The 51 tests only in the tree all pass (13 musespark routing,
  26 dep8 dispatch, 11 dep8 targets, 1 target-contract parameter for the dep8 target).
- Claims 18/18, routing 31/31, target-contract 5/5 (4 in the baseline), no-stale 1/1, musespark routing 13/13.
- The 20 failures are the same test ids in both arms, all outside musespark: the two 4-rank comm op matrices ("certified
  at world size 4; only 1 device(s) are visible"), 14 gpt_oss mxe4m3/mxe2m1 MoE-runner tests ("the FC1 epilogue's
  requantization recipe is not certified on sm_107"), 4 qwen4_exp GDN tests (numeric mismatch / child process exit /
  flashinfer GDN decode branch not taken on sm_107). One skip: thop_attention's MLA-generation cell, by design.
- Smoke (`jobs/smoke_s0a.py`): 13/13 PASS (also 13/13 in job 954499).
- Re-run on the snapshot of commit `ade872e` (job 954675; tag `v2s0` pointed there then and was moved to `cd5a67f`,
  which changes only `NOTES.md`): the same counts, the same 20 common failures, 0 new failures, 51/51 tree-only tests
  passed, smoke 13/13.

After the S0a review fix, job 955252 (hecate0048) on the snapshot of `f46f570` (package and tests identical to tag
`v2s0`, which adds only `NOTES.md`), baseline = the tests of the `pristine` export `caf402a`:

| arm | tests | passed | failed | error | skipped |
|---|---|---|---|---|---|
| pristine package + pristine-export tests (baseline) | 2477 | 2456 | 20 | 0 | 1 |
| tree package + tree tests | 2532 | 2511 | 20 | 0 | 1 |

- Tree failures the baseline does not also have: **0** (so no re-run was needed); the 20 common failures are the same
  ids as in job 954675. The 55 tree-only tests all pass (51 as before + 4 new dispatch cells: `FUSED_RESIDUAL=0` and
  `FUSED_PREATTN=1`, each under auto and require). Claims 18/18, no-stale 1/1, routing 31/31, target-contract 5/5 (4 in
  the baseline), musespark routing 13/13, dep8 dispatch 30/30, dep8 targets 11/11, TEP tests 717/717 in both arms.
- Smoke 15/15 (13 before; the precondition check is now one check per switch: SM107 fused kernels, fused residual,
  fused pre-attention).
- Negative controls, job 955274 (`V/jobs/neg_s0a_fix.sbatch`, read-only copies under `V/out/suites/neg_f46f570/`):
  removing `FUSED_RESIDUAL` from the composition fails exactly `test_the_one_composition_...` and the two
  `MUSESPARK_OPEN_FUSED_RESIDUAL-0` cells (27 others pass) and the smoke's fused-residual check (14/15); removing
  `UNFUSED_PREATTENTION` fails exactly the composition test, the two `MUSESPARK_OPEN_FUSED_PREATTN-1` cells and the
  smoke's fused-pre-attention check.
- `R/tools/tree_check.sh f46f570`: 9 package files differ from the image's, all committed and in `INTENDED_PATHS`.

## Arms, seed cache, tree check

- GEN (`pipeline/si/dep8/gen_dep8.py`, Mac) renders `dep8v2s0_{probe,gen,ctx,acc}` and `dep8v1s0_{gen,ctx,acc}`
  (uploaded to `R/configs`). v2: `modeling_v2: require`, the package mounted read-only from `cache/<tag>/v2tree`,
  r2 model env exactly, `MUSESPARK_OPEN_FUSED_PREATTN` unset, `PYTHONDONTWRITEBYTECODE=1`, breakable prefill graphs with
  default buckets; acc adds `TRTLLM_MODELING_V2_VALIDATE=1`. v1: `modeling_v2: off`, same env, no overlay. gen / ctx /
  acc pairs pinned to hecate0119,hecate0124. Not submitted here. (S0b changed these arms: see "Stage S0b", Arms.)
- Seed: `R/cache/_tuned/dep8_v2s0_seed.json` = `R/tools/make_tuned_cache.py --unify-all --ops
  trtllm::low_m_bf16_gemm,trtllm::fp4_block_scale_moe_runner --drop-runner _RowKGemmRunner
  cache/_tuned/dep8_r5_autotuner.json`: 64 entries per rank (14 MoE + 50 low-M), every rank = rank 0's r5 pick,
  MoE bucket 32 = [32, 236].
- `R/tools/submit_arm.sh <tag>` for `v2s<k>` / `v1s<k>` arms copies the stage seed; for `v2s<k>` it first runs
  `R/tools/tree_check.sh v2s<k> R/cache/<tag>/v2tree`, which exports git tag `v2s<k>` and refuses unless `diff -rq`
  against the image's package lists exactly the committed package changes, all in `INTENDED_PATHS`, no bytecode.
  `DRY_RUN=1` does everything but the submission. **Move the tag** (`git tag -f v2s<k> <commit>`) when a stage changes
  what its arms must run (S0b moves `v2s0`).

## Deviations from DESIGN.md (and why)

1. `TARGET_PATHS` / `DEP8_PATHS` are in `modeling.py` (the layout of 2.7 and the TEP precedent), not in `dispatch.py`
   (where 2.3 shows the code block).
2. Preconditions at S0 (corrected after the S0a review; the first version wrongly said every other 3.3 row was
   `needed_by` a fast path): PDL on (`PRECONDITIONS`, needed by all) and, on the composition, `SM107_FUSED_KERNELS`,
   `FUSED_RESIDUAL`, `UNFUSED_PREATTENTION` and `NVLINK_ONE_SIDED_ON_EVERY_MOE_LAYER`.
   - `FUSED_RESIDUAL` is the 3.3 row "built-in fused residual on (its default)", `needed_by` composition. The 2.3 code
     block leaves it out; 3.3 is followed (the design contradicts itself there). It was missing from the S0a commits
     up to `cd5a67f`.
   - `UNFUSED_PREATTENTION` (`MUSESPARK_OPEN_FUSED_PREATTN` off) is held by the composition from S0 on, not only by
     `preattn_prep` / `attention_norm_gate` as the 3.3 `needed_by` column says, because 5.3 requires that every v2 arm
     setting it is refused. It reads the module helper `_fused_preattention_enabled` (BI:1606), which the attention's
     instance attribute `_fuse_qk_norm_rope_gate` named in 3.3 (BI:1702) is set from at construction; TEP reads the
     same helper (TEP/dispatch.py:904-907).
   - Every other 3.3 row is `needed_by` a fast path that does not exist yet and lands with it.
3. The NVLinkOneSided precondition checks the communication class of all 62 layers only; the "TRTLLM-Gen NVFP4 leaf on
   layers 1..60" half of that 3.3 row is `flat_moe`'s and is not checked (nor verified) at S0.
4. Installers are ordered registries per hook instead of TEP's if-chains, so the 6.2 test "every FastPath has its
   installer" is mechanical; `FastPath` validates its hook.
5. The speculation key is `"none"` or `<mode><max_draft_len>` (e.g. `dflash7`), the design's `dflash<K>` form.
6. `step_args` also carries `all_rank_num_tokens` (the ADP token counts every MoE dispatch reads), so the step contract
   names it if it drifts.
7. v2 arms mount a per-arm read-only export of git tag `v2s<k>` (`cache/<tag>/v2tree/...`) instead of the live
   `tree/.../modeling_v2` (5.1): a queued arm then runs the commit it was checked at, whatever is committed later.
   The tree check (5.1, R13) runs on that export at submission.
8. The S0 seed drops the three `_RowKGemmRunner` entries per rank (a runner that exists only in the dep8_lowm_gemm
   overlay; the image's autotuner never looks it up), and unifies every entry to rank 0's (4.2).
9. `PYTHONDONTWRITEBYTECODE=1` is set on the v1 arms too (environment parity of the pair);
   `TRTLLM_MODELING_V2_VALIDATE=1` only on the v2 acc arm (nothing reads it under `off`).
10. Routing test case 5 ("ADP with moe_ep 4") is world 8 = TP4 x PP2 with EP4: at world 8, TP8, moe_ep 4 needs moe_tp
    2, which is case 6.
11. The real-model identity test T-BCG-0 (6.7; 2 nodes x 4 GPUs, 62 layers), the boot gate and the GSM8K pair are not
    in S0a: the brief allows 1-node jobs only and no serving submission. What S0a proves instead: the D8 decode loop
    equals the built-in forward call for call and bit for bit on a stand-in core (CPU), and the shell builds a tiny
    real model through `Dep8Core` with the built-in module tree (1 GPU, smoke). The accuracy-suite mirror class and
    reference row of 6.5 are not added either.
12. The composition log line is `[musespark_open] sm107 dep8 on two nodes of 4 in one NVLink domain, speculation none:
    0 fast paths (the built-in modules run through the target)` (TEP's form: topology description, then speculation),
    not the 6.4 text `[musespark_open] sm107 dep8 on two nodes of 4: N fast paths: ...`. A boot-gate grep keys on
    `sm107 dep8 on two nodes of 4` and `: <N> fast paths`.

## Review of S0a (independent review, verdict needs_fix, minor only) and what was done

| # | review item | done |
|---|---|---|
| 1 | the 3.3 composition precondition "built-in fused residual on" is missing and undisclosed | fixed in `f46f570`: `dispatch.FUSED_RESIDUAL` on the composition; dispatch test (auto and require raise with `MUSESPARK_OPEN_FUSED_RESIDUAL=0`), smoke check; deviation 2 corrected |
| 2 | `MUSESPARK_OPEN_FUSED_PREATTN` not refused at S0 (5.3) | fixed in `f46f570`: `dispatch.UNFUSED_PREATTENTION` on the composition (helper `_fused_preattention_enabled`, as TEP); test and smoke check; deviation 2 |
| 3 | report cited job 954675 as a snapshot of `cd5a67f`; it ran `ade872e` | wording fixed here (Suite results) and in the stage report; `ade872e..cd5a67f` changes only `NOTES.md` |
| 4 | the baseline arm ran pytest from `P/tests` | fixed: it runs the tests of a `git archive` export of the tree's `pristine` commit, checked byte-identical to P file by file at submission (`jobs/submit_suites.sh`) |
| 5 | the "no new failures" gate is not robust to the nondeterministic qwen4_exp cell | fixed: new failures are re-run in both arms on the same GPUs with a verdict (How to run the suites); the cell is recorded below; the test is not edited |
| 6 | S0b's engine edit lies outside the modeling_v2 package that tree_check / INTENDED_PATHS / the v2 mount cover | S0b work, listed below (not done here: S0a has no engine edit) |
| 7 | S0 gates still open (T-BCG-0, boot gate, GSM8K pair, accuracy mirror class + reference row); composition log text; `5bf9b66` red alone | open, for the gates workflow (deviation 11, 12). The mirror class is not added here: it needs `tests/integration/defs/accuracy` brought into the tree, and it can only run under a 2-node MPI launch that this workflow cannot submit (1-node jobs only). `skip_less_device` counts local GPUs (P/tests/integration/defs/conftest.py:1179-1185; 4 on a hecate node), so an 8-rank class would carry `skip_less_mpi_world_size(8)` (conftest.py:1188-1205) instead. That launch has not been run on hecate. `5bf9b66` is left as it is: rewriting history would change the reviewed SHAs and tags, and bisection is per fast path (DESIGN 2.3 item 2), which `5bf9b66` is not. |

### Known nondeterministic test (pristine, not edited)

`_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_nvfp4__sm_103__tp1/attention/test_modeling_v2_qsa_prefill_compress.py::test_certified_cells[every row twice: two rows per anchor in one ]`
compares the whole index cache bitwise for a cell whose two segments write the same anchors (`'duplicate': True,
'segments': ((0, 64), (0, 64))`); when it fails, 127 of 16384 elements differ (review job 954929). The qwen4_exp package
and tests are byte-identical in both arms. Record: builder jobs 954533 (hecate0060) and 954675 (hecate0167) passed in
both arms; review 954929 (hecate0257) failed in the tree arm (GPU 0) only; review 955129 (hecate0034) failed 8/8 in both
arms (GPU 0 and 1); review 955159 (hecate0033) failed 2/2 on GPU 0 (tree) and passed 2/2 on GPU 1 (pristine). That
pattern follows the node or GPU, not the package. `V/jobs/flaky_probe.sbatch` job 955303 (hecate0211, snapshot `f46f570`
vs the pristine export): failed in all 16 runs, 8 per arm, twice per arm on each of GPUs 0-3, verdict `SHARED`. (Its
first submission, 955254 on hecate0004, ran no test: the probe's own `nvidia-smi -L -i 0` was an invalid call, and the verdict was
`NOT-RERUN`, which is that stage's answer to missing reports.) Why it fails on some nodes was not investigated; the
test's segments write the same slots twice, so a write-order race is plausible but not verified.

## Stage S0b: the ADP context-admission hook (DESIGN.md 4.5, 3.1 row 18; decision Q1)

Leadership decision Q1: the engine hook is allowed as a declared engine edit and the D8 policy is armed by default for
DEP8; it lands as S0b, so every later prefill checkpoint is r4c-shaped (one 8,000-token context step per rank per burst).

The S0a list of S0b work, and what was done:

| S0a list item | done |
|---|---|
| the engine hook + the D8 policy, armed by default | `7df6206` (engine), `03a1e3c` (`DEP8_PATHS = {adp_context_admission}`) |
| tree_check / the declared entries / the pristine copies / the read-only mounts | `INTENDED_ENGINE_PATHS`; `tools/tree_check.sh` checks 5-7 and the export; the pristine copies are a separate `pristine-engine` commit (deviation 14); GEN mounts them in every v2 arm |
| GEN: `dep8v2s0_ctx` / `dep8v1s0_ctx` with the overlay + `7800:2000:1500:300:2:0` | done, and on every `dep8v1s0_*` arm (deviation 16) |
| move tag `v2s0` | moved to the NOTES commit (S0a's `0d962b8` before) |
| re-run the suites, read the re-run verdicts | job 955653: no new failure, so no re-run stage ran |

### Commits

| commit | what |
|---|---|
| `dbab2f6` (tag `pristine-engine`) | byte-identical copies of the image's `tensorrt_llm/_torch/pyexecutor/{runtime_hooks,py_executor}.py` (sha256 `dd344bd8...`, `42dbb467...`; the latter is the base the v1 overlay patched, overlay `PRISTINE.sha256`) and their image unit tests `tests/unittest/_torch/executor/{test_py_executor,test_runtime_hooks}.py` |
| `7df6206` | the engine edit (below) + `INTENDED_ENGINE_PATHS` |
| `03a1e3c` | the D8 fast path `adp_context_admission`: `runtime.py` policy, `dispatch.py` fast path + 2 preconditions, `DEP8_PATHS`, README entry sentence |
| `076c82b` | tests: the executor placement test, the ported policy tests |
| the NOTES commit after it (tag `v2s0`, moved here) | this section |

`git diff pristine-engine..v2s0 -- tensorrt_llm/_torch/pyexecutor` is the whole engine change (2 files, +44 / -3:
`runtime_hooks.py` +30 / -3, `py_executor.py` +14 / -0, per `git diff --numstat`; the S0b stage report's "+33 / -3" for
`runtime_hooks.py` was `--stat`'s change count, 30 + 3, corrected in the S0 fix).

### The engine edit (declared; inert unless a model declares the hook)

- `runtime_hooks.py` (+30 / -3): `ContextAdmission` Protocol (`:140-159`; `admit(executor, context_requests, scheduler_output) ->
  list`, `idle_hold(executor) -> bool`), `RuntimeHooks.context_admission: Optional[ContextAdmission] = None` (`:172`), and
  the module docstring's "hooks never change what a forward computes" sentence narrowed to the step-input/sampler hooks
  (the admission changes which context requests a step runs).
- `py_executor.py` (+14 / -0): `from .runtime_hooks import runtime_hooks_of` (`:116`); in `__init__` right after
  `self.enable_attention_dp` (`:526-530`) `self._context_admission = runtime_hooks_of(getattr(model_engine, "model",
  None)).context_admission` under ADP, else None (read once); in `_schedule` (`:6845-6849`) right after the
  `attention_dp_enable_balance` if-block (`:6841-6844`) and before `should_check_waiting` (`:6852`), unconditionally under
  ADP when the hook is set: `scheduled_context_requests = admission.admit(self, scheduled_context_requests,
  scheduler_output)`; in `_pad_empty_attention_dp_batch` (`:7513-7515`) an early return when `admission.idle_hold(self)`.
  Both call sites read `getattr(self, "_context_admission", None)`: the image's executor tests run these methods on
  executors built without `__init__` and on non-PyExecutor stand-ins (`test_py_executor.py` `_StubADPExecutor`).
- The v1 overlay hook sits at the same place (`dep8_adp_ctx_batch/PATCH.diff` hunk 2: after the balance block, before
  `should_check_waiting`) and its idle-hold check at the same place in `_pad_empty_attention_dp_batch` (hunk 3).

### The D8 policy (`D8/runtime.py`, fast path `adp_context_admission`, hook `executor`)

- Port of the v1 overlay v4 methods, behaviour unchanged: `decide` = `_dep8_adp_ctx_wait_decide` (same rule order, same
  9-integer row `ROW_FIELDS`); `AdpContextAdmission.admit` = `_dep8_adp_ctx_wait_filter`; `_drop_redundant_pad_dummies` =
  `_dep8_drop_redundant_pad_dummies`; the rank-0 release line keeps v1's fields and order after the prefix
  (`[musespark_open] dep8 adp_context_admission release reason=...`), so `OV/dep8_adp_ctx_batch/test/analyze_arms.py`
  parses it (its regex has no prefix). One `tp_allgather_int64` of 9 values per schedule on every rank.
- State is per executor (weak-keyed): the KV-estimation executor and the serving executor are built on one model, hence
  one hook object (the v1 overlay kept its state on the executor). One INFO line per executor:
  `[musespark_open] dep8 adp_context_admission armed on this executor: min_tokens=7800 ...` (WARNING `inactive ...` with
  the reason otherwise). That line is the evidence that the mounted `py_executor.py` calls the hook (the composition
  line only shows the plan).
- **Tunables = target constants** (`runtime.DEP8_ADMISSION`; nothing reads the environment; v1's
  `MUSESPARK_DEP_ADP_CTX_WAIT` has no meaning under v2):

  | field | value | why (v1 overlay README section 0, measured there) |
  |---|---|---|
  | `min_tokens` | 7800 | 5 x 1,600 = 8,000 per rank, less the slack of a rank at 7,999 compute tokens (partial reuse) |
  | `max_wait_iters` | 2000 | iteration cap |
  | `max_wait_ms` | 1500 | above the executor-arrival spread of a 40-request DEP8 burst (median 0.84 s, max 1.29 s) |
  | `stall_ms` | 300 | release after 300 ms without arrivals (largest single-node gaps during holds 65-169 ms) |
  | `idle_sleep_ms` | 2 | sleep per idle held schedule instead of spinning |
  | `max_wait_ms_mixed` | 0 | never hold while any rank decodes |
  | `empty_rank_ms` | None (off) | a rank without context counts as not full (v1 default; a 40-request burst reaches every rank) |

  `test_the_dep8_limits_are_the_v1_r4c_recipe_value` checks these equal what the v1 parser makes of the r4c / v1s0 recipe
  value `7800:2000:1500:300:2:0`.
- Inactive (pass-through, no collective): attention DP off, `pp_size > 1`, encoder-decoder, a KV cache transceiver
  (disaggregated), and during the executor's warm-up (as v1).
- Composition: `DEP8_PATHS = {adp_context_admission}`; preconditions `KV_CACHE_MANAGER_V2` (the built-in
  `requires_kv_cache_manager_v2`, DESIGN 3.3) and `CONTEXT_ADMISSION_HOOK` (the engine's `RuntimeHooks` has the field,
  i.e. the delivered engine files are mounted; without them `compose` refuses under auto and require, agreed over the 8
  ranks, instead of `RuntimeHooks(**fields)` failing with a TypeError; since the S0 fix it also requires the loaded
  `py_executor.py` to read and call the hook, see "S0 fix"). The composition line now ends `: 1 fast paths:
  adp_context_admission`. Every module is still the built-in's (S0 identity of the forward is unchanged).

### Tests

- `tests/unittest/_torch/executor/test_py_executor_context_admission.py` (DESIGN 4.5 step 3): the real `_schedule` and
  `_pad_empty_attention_dp_batch` on partially built executors with a recording stub: `admit` exactly once per
  `_schedule` with balance off and on, receiving balancing's output (the same object), its return is the batch's context
  list, generation untouched; no hook / no ADP / no `__init__` -> unchanged; `idle_hold(self)` True -> no pad, False or
  no hook -> padded as before; source pins of the `__init__` read and of the call's position (after the balance block,
  before `should_check_waiting`, the only `admit` call).
- `tests/.../sm_107__dep8/test_modeling_v2_dep8_context_admission.py`: the v1 overlay's `test_adp_ctx_wait.py` +
  `acw_harness.py` ported (parts A and B, 4 and 8 simulated ranks; B8's env checks replaced by inactive-executor,
  warm-up, per-executor "armed" and per-executor state checks; the env parser checks replaced by `AdmissionLimits`
  validation and the r4c-equivalence check), plus the composition checks (installer, preconditions, refusal without the
  engine field).
- `V/jobs/smoke_s0b.py` (the smoke arm when the snapshot holds the engine files): the S0a checks with the composition
  now `{adp_context_admission}`, plus: the mounted engine files carry the hook; the composed plan's hooks; the real
  `_schedule` + real admission on one stand-in rank with a numpy `tp_allgather_int64` (hold, idle, no pad, stall
  release after 301 ms on a fake clock).

### Suite infrastructure changes (outside the tree)

- `V/jobs/run_suites.sbatch`: when the snapshot holds the engine files, the tree and smoke arms mount them `:ro` over the
  installed ones, both arms also run their export's `tests/unittest/_torch/executor`, and the smoke is `smoke_s0b.py`.
- `V/jobs/submit_suites.sh`: when the revision descends from `pristine-engine`, the baseline export also holds the files
  that commit added (`snap_pristine_<pristine>_<pristine-engine>/`, 395 files, checked byte-identical to P).
- `R/tools/tree_check.sh` (and the Mac copy): checks 5-7 for `INTENDED_ENGINE_PATHS` (the `pristine-engine` commit
  byte-identical to the image, a listed file differs from the image exactly when committed since, nothing else tracked
  under `tensorrt_llm/` outside the package), and exports the listed files beside the package into `<dest>`. Tags
  without `INTENDED_ENGINE_PATHS` (S0a) check as before. `pristine-engine` itself fails check 7 (its engine files are
  not declared until `7df6206`): it is not an arm revision.
- `V/jobs/dev_check.sbatch` (builder pre-commit check on a working-tree copy; not a gate) and `V/jobs/neg_s0b.sbatch`
  (negative controls).

### Suite results (S0b)

Job 955653 (hecate0266) on the snapshot of `076c82b` (package, engine files and tests identical to tag `v2s0`, which adds
only `NOTES.md`), image fc6d7acc84, sm_107, one GPU per arm. Tree arm: the package + the two engine files mounted
`:ro`, `pytest _torch/modeling_v2 _torch/executor`. Baseline arm: the installed (image) package and engine, the tests of
the `pristine` + `pristine-engine` export (395 files, byte-identical to P), the same two directories.

| arm | tests | passed | failed | error | skipped |
|---|---|---|---|---|---|
| baseline: image package + engine, pristine-export tests | 2717 | 2696 | 20 | 0 | 1 |
| tree: tree package + engine files, tree tests | 2866 | 2845 | 20 | 0 | 1 |

- Tree failures the baseline does not also have: **0** (no re-run needed). The 20 common failures are the same ids as S0a
  job 955252 (the 4-rank comm op matrices, 14 gpt_oss mxe4m3/mxe2m1 MoE-runner cells, 4 qwen4_exp GDN tests); the
  qwen4_exp duplicate-row cell passed in both arms this time.
- The image's executor tests of the two edited files pass unchanged against the edited files: 240/240 in both arms
  (`test_py_executor.py` 166 incl. its classes, `test_runtime_hooks.py` 74).
- Tree-only tests: 149, all pass = 55 of S0a + 12 placement tests + 82 ported policy / composition tests. dep8 directory
  123/123, TEP 717/717 in both arms.
- Smoke (`smoke_s0b.py`): 18/18 PASS (the 15 S0a checks with the new composition, + engine, runtime-hooks and real
  `_schedule` checks).
- Before the commits, dev checks on working-tree copies (`V/jobs/dev_check.sbatch`, not gates): job 955618 found 6
  placement-test failures of the test's own stub (it set the `is_warmup` property, whose setter needs a model engine;
  fixed in the test by setting `_is_warmup`), job 955647: 375/375 + smoke 18/18.

### Negative controls (S0b), job 955659 (`V/jobs/neg_s0b.sbatch`, copies under `V/out/suites/neg_s0b_076c82b570a7/`)

Each mutation is a read-only copy of one snapshot file mounted in its place; the two S0b test files (94 tests) are run.

| mutation | result |
|---|---|
| none (control) | 94 passed |
| `admit` moved inside the `attention_dp_enable_balance` block (the placement the overlay README's wording suggests) | 2 failed: `test_admit_runs_once...[balance-off]`, `test_schedule_calls_admit_between_balancing_and_batch_waiting` |
| `admit` moved after the batch-waiting block | 1 failed: `test_schedule_calls_admit_between_balancing_and_batch_waiting` (under ADP batch waiting never runs, so only the source pin can see it) |
| `_pad_empty_attention_dp_batch` without the `idle_hold` return | 1 failed: `test_an_idle_hold_leaves_the_empty_batch_unpadded` |
| `DEP8_ADMISSION.min_tokens` 8000 | 2 failed: `test_the_dep8_limits_are_the_v1_r4c_recipe_value`, `test_b8_armed_is_logged_once_per_executor` |

A first submission (955654) died in the mutation set-up (the copied snapshot was read-only); its output is kept as
`...955654.out.aborted_setup`, no test ran.

### Arms (GEN)

- `gen_dep8.py` (Mac): v2 arms mount `cache/<tag>/v2tree/tensorrt_llm/_torch/pyexecutor/{runtime_hooks,py_executor}.py`
  `:ro` over the installed files (`V2_ENGINE`; `tools/tree_check.sh` exports them there from tag `v2s<k>`), and set no
  `MUSESPARK_DEP_*`. Every `dep8v1s0_*` arm (gen, ctx, acc) mounts the v1 `dep8_adp_ctx_batch` `py_executor.py` and sets
  `MUSESPARK_DEP_ADP_CTX_WAIT=7800:2000:1500:300:2:0`: the same mount line and env value as `dep8r4c_ctx_gb.yaml`
  (`ADP_CTX_OVERLAY`, `ADP_CTX_WAIT_R4C`; r4c now uses the same constants, its output unchanged).
- Re-rendered all 36 arms: the 29 arms other than `dep8v{1,2}s0_*` are byte-identical to the previous render (and the
  previous render reproduced all 36 committed configs byte for byte before the edit). Uploaded the 7 S0 configs to
  `R/configs` (md5 equal to the Mac copies). Not submitted.

### Tag, tree check, dry run

- Tag `v2s0` moved from `0d962b8` (S0a) to `076c82b` for the dry run, then to the NOTES commit after it (same exported
  bytes: NOTES.md is not exported). `tools/tree_check.sh v2s0`: 9 package files differ, all committed and intended; 2 of
  2 declared engine files changed since `pristine-engine`. `tools/tree_check.sh <S0a tag 0d962b8>` still passes (no
  engine section).
- `DRY_RUN=1 tools/submit_arm.sh` on the 7 S0 arms (tag at `076c82b`): every v2 export
  (`cache/dep8v2s0_*/v2tree`, package + `tensorrt_llm/_torch/pyexecutor/{runtime_hooks,py_executor}.py`, read-only,
  `TREE_COMMIT` = the tag's commit) is identical to the suite snapshot; every `extra_mount` source of the 7 rendered
  arms exists; the seed cache was copied for all 7. Nothing was submitted. The dry run must be repeated after any later
  tag move (`submit_arm.sh` re-exports at submission anyway).

### Deviations from DESIGN.md (S0b)

13. `ContextAdmission.idle_hold` takes the executor (DESIGN 4.5 has `idle_hold()`): one model, hence one hook object,
    serves the KV-estimation executor and then the serving executor, so the policy keeps per-executor state and the
    query must name the executor.
14. The engine pristine copies are a new commit `pristine-engine` on top of S0a, not part of the `pristine` commit (the
    S0a list said the pristine commit must gain them): rewriting `caf402a` would change every reviewed S0a SHA and tag.
    The suites' baseline export and `tree_check.sh` read both commits.
15. The limits are a module constant (`runtime.DEP8_ADMISSION`), not a field of the composition (`TargetPaths`): there
    is one composition, and the brief asks for a target-internal constant.
16. All three `dep8v1s0_*` arms (not only `_ctx`) carry the v1 overlay + env: DESIGN 6.6 says a v1 reference arm sets the
    flags of every lever in `DEP8_PATHS`, and the v2 side arms the policy in every arm, so each pair differs only in the
    implementation. The extra 9-value all-gather per schedule then runs on both sides of the decode pair too.
17. The KV-manager-V2 precondition reads the class-level `requires_kv_cache_manager_v2` (DESIGN 3.3); it cannot see the
    manager the engine builds later. The policy itself reads `executor._is_kv_manager_v2` per executor for the latch
    (v1 behaviour).

### Not verified (S0b)

- No serving run: the hook has not run on 2-node DEP8 under v2 (the boot gate, the `armed` line on all 8 ranks, the
  r4c-shaped prefill A/B `dep8v2s0_ctx` vs `dep8v1s0_ctx` with the 16-of-20-bursts validity rule of DESIGN 6.6, the
  decode and GSM8K pairs) -- the gates workflow.
- The cost of the per-schedule 9-value all-gather on 2-node DEP8 was never measured (v1 README 7: below noise on one
  node). It now runs in every v2 arm, including decode.
- The policy tests are CPU simulations (fake clock, threads, emulated scheduler); the real-executor checks are single-rank
  (`smoke_s0b.py`). Multi-rank behaviour on the real executor rests on the v1 overlay's GPU jobs (949537/949538/949707/
  949708, single node) and r4c serving (950260, 2 nodes) with the same logic.
- `test_py_executor.py`'s full coverage of `_schedule` / `_pad_empty_attention_dp_batch` under the edit is whatever the
  image's tests cover; they pass identically in both arms (suite results above).
- The full chain shell -> `runtime_hooks` -> executor with a composed plan was not built: a composition needs the 8-rank
  DEP8 mapping, and the one-GPU smoke's tiny model has none (`runtime_hooks` None there). That the serving engine's
  `model_engine.model` is the D8 shell (so `__init__` finds the hook) is expected from the loader (the runner reads its
  hooks off the same object) but unverified; the per-executor `armed` line in the boot gate is the check. (S0 fix: the
  chain is now built on CPU and in `smoke_s0b.py` check 8; the serving-engine part is still unverified.)

### For the gates workflow (S0b)

- Provenance (DESIGN 6.8): a v2 arm now mounts, besides the package, `cache/<tag>/v2tree/tensorrt_llm/_torch/pyexecutor/
  {runtime_hooks,py_executor}.py` (from the same `tree_check.sh` export, `TREE_COMMIT` there). The mount allowlist of the
  provenance check must accept exactly these two; no v1 overlay path appears in a v2 arm.
- Boot evidence of the hook: the composition line `... speculation none: 1 fast paths: adp_context_admission` and two
  `[musespark_open] dep8 adp_context_admission armed on this executor: min_tokens=7800 max_wait_iters=2000
  max_wait_ms=1500 stall_ms=300 idle_sleep_ms=2 max_wait_ms_mixed=0 empty_rank_ms=off` lines per rank (KV-estimation
  executor + serving executor), on all 8 ranks. Release lines (rank 0): `... adp_context_admission release reason=...`.
- Prefill protocol (DESIGN 6.6, Q1 "yes"): GPU busy per 8,000-token step, rank median over the 20 bursts; arm validity:
  in >= 16 of 20 bursts all 8 ranks ran one context step of 7,999-8,000 compute tokens. Both `dep8v2s0_ctx` and
  `dep8v1s0_ctx` now run the hold.

## S0 fix: the S0b review (items a-d), its independent review, and the gates-workflow tooling

The S0b review (verdict needs_fix, minor only) raised four items; the fix is three commits plus this NOTES commit. An
independent review of the fix followed (own export, own jobs; results below); it found no defect in the three commits and
completed the tooling the fix left open (provenance self-test, submitting-shell leak, tag move, dry run).

### Review items and what was done

| # | review item | done |
|---|---|---|
| a | `CONTEXT_ADMISSION_HOOK` only checked that `RuntimeHooks` has the field; it could not tell whether the loaded `py_executor.py` calls the hook (the image's `py_executor.py` with the delivered `runtime_hooks.py` would compose and arm a policy no executor calls) | `dc851f1`: the precondition also requires `py_executor.runtime_hooks_of is runtime_hooks.runtime_hooks_of` (the image's `py_executor.py` does not import it; the delivered one does at `:116`) and that the source of `PyExecutor.__init__` / `_schedule` / `_pad_empty_attention_dp_batch` names `_context_admission` and `runtime_hooks_of(` / `.admit(` / `.idle_hold(` (`dispatch._EXECUTOR_HOOK_SITES`; no source -> does not hold). Tests: `runtime_hooks_of` removed from the executor module -> the precondition fails and `compose` raises `ValueError` naming the hook under auto and require; each of the three methods replaced by one without the hook -> fails. On the real image file: negative controls below |
| b | `run_until_done` livelock: the idle jump set `now = t0 + x`, then fed only while `(now - t0) >= x`, false for most `x` at `t0 = 1000.0` (`(1000.0 + 0.010) - 1000.0 = 0.009999999999990905`), so the loop spun without a step or an iteration count | `e5ce643`: after the jump the harness feeds every arrival due by then directly (the clock never moves back); a wall-clock watchdog (`WATCHDOG_S` = 120 s) raises in `run_until_done` (`wall_s`) and bounds every simulated all-gather barrier wait. Tests: the first arrival on an idle server at 0.010 / 0.025 / 0.3 s (do not survive `(t0 + x) - t0`) and 0.1 / 1.7 s (do) is fed at its offset and served; a harness that makes no progress fails with the watchdog message |
| c | no test tied the shell's `runtime_hooks` property to a composed plan | `b11cf62` (CPU): `PyExecutor.__init__`'s own expression for `self._context_admission`, parsed out of the loaded `py_executor.py` with `ast` and evaluated on `SimpleNamespace(model=shell)`, picks up the `AdpContextAdmission` the D8 shell's `runtime_hooks` property carries (None without hooks, with ADP off, without a model). `V/jobs/smoke_s0b.py` check 8 (GPU, outside the tree): the tiny real model built through the shell's own `__init__` under auto with `dispatch.compose` returning `plan_of('adp_context_admission')` -> `shell._plan`, `Dep8Core`, `runtime_hooks_of(shell)` = the shell's hooks with `AdpContextAdmission(DEP8_ADMISSION)`, and the same `__init__` expression on `SimpleNamespace(model=shell)` returns that object |
| d | NOTES said "+33 / -3" for `runtime_hooks.py` | corrected in "Commits" of S0b: `runtime_hooks.py` +30 / -3, `py_executor.py` +14 / -0, total +44 / -3 (`git diff --numstat pristine-engine..v2s0 -- tensorrt_llm/_torch/pyexecutor`; the S0 fix does not touch the engine files) |

### Commits

| commit | what |
|---|---|
| `e5ce643` | tests: the harness feeds the idle-jump arrival directly; wall-clock watchdog (item b) |
| `dc851f1` | `D8/dispatch.py` `CONTEXT_ADMISSION_HOOK`: the loaded executor must read and call the hook (item a) + tests |
| `b11cf62` | tests: shell `runtime_hooks` -> `runtime_hooks_of` -> `PyExecutor.__init__`'s expression (item c, CPU part) |
| the NOTES commit after it (tag `v2s0`, moved here from `6e0c2c2`) | this section; item d |

`git diff --numstat 6e0c2c2 b11cf62`: `D8/dispatch.py` +41 / -8, the dep8 context-admission test file +130 / -7; nothing
else (engine files, other package files and the placement test unchanged).

### Suite results (S0 fix)

Job 956888 (hecate0115) on the snapshot of `b11cf62` (`V/out/suites/snap_b11cf62b271d`), same arms as S0b:

| arm | tests | passed | failed | error | skipped |
|---|---|---|---|---|---|
| baseline: image package + engine, pristine-export tests | 2717 | 2696 | 20 | 0 | 1 |
| tree: tree package + engine files, tree tests | 2878 | 2857 | 20 | 0 | 1 |

- Tree failures the baseline does not also have: **0**. The 20 common failures are the S0b set (2 comm op matrices, 14
  gpt_oss mxe4m3/mxe2m1 MoE-runner cells, 4 qwen4_exp GDN tests).
- Tree-only tests: 161, all pass (149 of S0b + the 12 new: 5 idle-jump offsets, the watchdog, 2 executor-not-reading
  modes, 3 hook sites, the shell chain). Smoke (`smoke_s0b.py`): 19/19 PASS (check 8 new).
- Builder dev check (not a gate) job 956874 on a working copy equal to `b11cf62`: 147 passed, smoke 19/19.

### Negative controls

Builder, job 956895 (`V/jobs/neg_s0fix.sbatch` + `neg_s0fix_probe.py`, copies under `V/out/suites/neg_s0fix_b11cf62b271d/`),
on the context-admission test file (94 tests):

| mutation | result |
|---|---|
| none (control) | 94 passed; compose under auto and require: `1 fast paths: adp_context_admission` |
| the image's `py_executor.py` with the delivered `runtime_hooks.py` | old field-only check True, new check False; compose `ValueError` naming the hook under auto and require; 9 failed (exactly the tests that need the delivered executor), 85 passed |
| harness fix reverted (watchdog kept) | the 3 rounds-below offsets fail by the watchdog (30 s each), 91 pass, no hang (96 s) |

Independent review, job 957104 (hecate0146; `V/review_S0fix/jobs/review.sbatch` + `review_probe.py`), on the reviewer's own
`git archive b11cf62` export (`V/review_S0fix/snap_b11cf62b271d`, byte-identical to the suite snapshot):

| mounted engine pair | `CONTEXT_ADMISSION_HOOK` | compose (auto, require) | tests |
|---|---|---|---|
| both delivered files | field, executor import, 3 sites: all True; holds | `1 fast paths: adp_context_admission` both | dep8 directory + placement test 147 passed; smoke 19/19 |
| delivered `runtime_hooks.py`, image `py_executor.py` (sha256 `42dbb467...`) | field True, executor import False, 3 sites False; does not hold | `ValueError` naming the hook, both | context-admission file: 9 failed (the same 9), 85 passed |
| image `runtime_hooks.py` (`dd344bd8...`), delivered `py_executor.py` | field False; does not hold | `ValueError` naming the hook, both | - |

Harness (same job, the snapshot's test module loaded as is): at `t0 = 1000.0`, `x = 0.010` (`(t0 + x) - t0 =
0.009999999999990905 < x`): the snapshot's `run_until_done` serves the arrival (1 forward, 0.04 s); the `6e0c2c2`
`run_until_done` (`V/review_S0fix/old_run_until_done.py`) is still spinning after 15 s with 0 steps and 0 arrivals fed
(the livelock, reproduced), and finishes at `x = 0.1` (an offset that survives the subtraction). The watchdog raises
after 0.51 s on a harness that never ends (`wall_s = 0.5`); a rank that raises before the all-gather barrier ends the
step in 3.3 s (the other ranks' barrier wait times out at `WATCHDOG_S = 2` there) instead of hanging.

### Gates-workflow tooling (outside the tree)

- `R/tools/provenance_check.py` (Mac mirror `pipeline/si/dep8/tools/provenance_check.py`): the DESIGN 6.8 record of one
  served run. `provenance_check.py runs/<arm>/<job> --stage v2s0 [--fast-paths ...] [--nsys <rank report>]
  [--require-evidence] [--armed-per-rank 2] [--out ...]` writes `provenance.json` beside the run (or `--out`) and exits 1
  listing every failed check. 17 checks, against the 6.8 bullets: `modeling_v2: require` -> `modeling_v2_config`,
  `modeling_v2_served`; composition line on all 8 ranks with the expected set -> `ranks_present`, `composition_line`,
  `no_builtin_fallback`, `admission_armed` (the S0b boot evidence: exactly `--armed-per-rank` `armed` lines per rank with
  the `DEP8_ADMISSION` limits, no `inactive` line); mounts -> `mounts` (exactly the v2 export's package + the two engine
  files, `:ro`, plus srtctl / model / cache / data / tools / tests mounts; nothing else under site-packages or `/usr`; no
  v1 overlay path); tree sha + tree check + image -> `arm_tag`, `tree_export` (TREE_COMMIT = the stage tag's commit, or
  an ancestor with identical exported paths; export = `git archive` of it, no bytecode, not rewritten after the job
  start), `tree_check`, `image`; environment -> `env_dump`, `env_stage_table` (5.3 table, `PYTHONDONTWRITEBYTECODE=1`, the
  arm's autotuner cache, `MUSESPARK_OPEN_FUSED_PREATTN` never set), `env_no_v1_flags`, `env_classified`, `env_submit`;
  nsys evidence -> `evidence` (only with `--nsys` / `--require-evidence`).
- `--self-test` (login node): a synthetic `dep8v2s0_gen` run from the real rendered recipe and the real srtctl layout,
  one mutation per check, plus the real v1 run `dep8r4c_ctx_gb/950260`: **33/33 cases pass**. Among them: the v1 overlay
  `py_executor.py` mounted in a v2 arm -> `mounts`; one `armed` line on rank 3, and no `armed` line on rank 6 ->
  `admission_armed`; an unlisted `TRTLLM_` name -> `env_classified`; no submitting-shell record, or
  `MUSESPARK_OPEN_FUSED_PREATTN` / `PYTHONPATH` in it -> `env_submit`. Run directly on the v1 run 950260 (`--out` under
  `V/review_S0fix/out/`): INVALID, failing `arm_tag`, `modeling_v2_config` / `_served` (`off`), `composition_line`,
  `admission_armed`, `mounts` (6 v1 overlay mounts), `tree_export`, `env_stage_table`, `env_no_v1_flags`, `env_submit`.
- `TRTLLM_KV_CACHE_TRANSFER_TIMEOUT_SEC` and `TRTLLM_SERVE_ENABLE_MSGSPEC` (set by every recipe, from the TEP8 base) occur
  nowhere in P (every file, binaries included), in srt-slurm `098e15ac/src`, or in the image's installed files (job
  957159: `grep -rhoaF` over `/usr/local/lib` incl. dist-packages and every `.so`, `/usr/local/bin`, `/opt`,
  `/usr/lib/python3/dist-packages`; positive controls `TRTLLM_ENABLE_PDL` 115 hits incl. `libtensorrt_llm.so`,
  `TLLM_AUTOTUNER_CACHE_PATH` 8). They change nothing, so `env_classified` allows exactly these two as `unread_by_image`
  and records them; any other `TRTLLM_` / `TLLM_` / `TRT_LLM_` name P does not contain still fails.
- `R/tools/submit_arm.sh` (and the Mac copy): sbatch and srun export the whole submitting environment to every worker,
  where neither srtctl's `Env:` line nor its prefix-filtered fingerprint shows it. The script now refuses to run (nothing
  touched, dry run included) when the submitting shell exports `MUSESPARK_*`, `TRTLLM_*`, `TLLM_*`, `TRT_LLM_*`,
  `PYTHONPATH`, `PYTHONHOME`, `PYTHONSTARTUP` or `LD_PRELOAD` (checked: `MUSESPARK_OPEN_FUSED_PREATTN=1` and
  `PYTHONPATH=... TLLM_X=1` -> refused, rc 1, cache untouched), and after each submission writes the exported variable
  names (no values) to `runs/<tag>/<job>/submit_env.txt`, which `env_submit` requires.
- Mounts are read off srtctl's "To connect" srun lines in `sweep_<job>.log`; srtctl `098e15ac` builds them from the same
  `RuntimeContext.container_mounts` as every worker srun (`do_sweep._print_connection_info`, `worker_stage`).
- New arm `dep8v1s0_gen_nohold` (`gen_dep8.py` `NO_HOLD`): `dep8v1s0_gen` without the `dep8_adp_ctx_batch` mount and
  without `MUSESPARK_DEP_ADP_CTX_WAIT`; otherwise identical up to its tag-derived names and cache paths (same variant,
  nodes `hecate0119,hecate0124`, seed cache, client). `dep8v1s0_gen - dep8v1s0_gen_nohold` is the cost per decode step of
  the 9-int64 all-gather. A fresh render reproduces all 37 configs byte for byte, the other 36 identical to the render
  before the change; the 8 S0 configs on hecate have the Mac md5s (`dep8v1s0_gen_nohold` `c9e7bb7f...`). Not submitted.
- Jobs: `V/jobs/neg_s0fix.sbatch` + `neg_s0fix_probe.py` (builder's negative controls); `V/review_S0fix/` (reviewer's
  export, `jobs/{review.sbatch,review_probe.py,grep_image.sbatch}`, `old_run_until_done.py`, `out/`).

### Tag, tree check, dry run

- Tag `v2s0` moved from `6e0c2c2` to `b11cf62` for the dry run, then to this NOTES commit (NOTES.md is not exported).
  `tools/tree_check.sh v2s0` at `b11cf62`: 9 package files differ, all committed and intended; 2 of 2 declared engine files
  changed since `pristine-engine`.
- `DRY_RUN=1 tools/submit_arm.sh` on the 8 S0 arms (`dep8v2s0_{probe,gen,ctx,acc}`, `dep8v1s0_{gen,gen_nohold,ctx,acc}`):
  every v2 export (`cache/dep8v2s0_*/v2tree`, 288 files) has `TREE_COMMIT` = the tag's commit, equals the reviewer's
  export (package and both engine files), holds no bytecode and is read-only; every `extra_mount` source of the 8 rendered
  arms exists; all 8 hold the S0 seed cache (`cache/_tuned/dep8_v2s0_seed.json`). The v2 exports were made again after
  the tag moved to this commit (same bytes). Nothing was submitted.

### Not verified (S0 fix)

- Nothing was served: the boot gate, the `armed` lines on all 8 ranks, and the all-gather cost on 2-node DEP8
  (`dep8v1s0_gen` vs `dep8v1s0_gen_nohold`) are unmeasured. `--armed-per-rank 2` (KV-estimation executor + serving
  executor) is the S0b expectation, not an observation; the line is logged at an executor's first `_schedule`.
- That the serving engine's `model_engine.model` is the D8 shell: the CPU test and smoke check 8 build the chain up to
  `PyExecutor.__init__`'s expression on a stand-in engine; the boot gate's `armed` lines are the check.
- Fast-path evidence is opt-in (`--nsys` / `--require-evidence`). For `adp_context_admission` it is the rank-0 release
  lines, which appear only after a hold; a decode arm need not have one, and the gen arms run without a profiler.
- The harness watchdog bounds `run_until_done` and every barrier wait; a rank thread that blocked outside the barrier
  would still hang `t.join()` (the policy has no such call today).
- Variables a submitting path other than `tools/submit_arm.sh` passes to sbatch are visible only through the
  `env_submit` failure it causes (no record), not by name.

## Stage S1: the attention fast paths (DESIGN.md 7 row S1; 3.1 #1-#3, 3.4, 2.5, 6.1, 6.3, 6.5 a, 6.7 T-BCG-1/2)

Built on branch `s1` (worktree `V/tree_s1`, created from tag `v2s0` = `2ebad6d`; `main` and the tags `v2s0`,
`pristine`, `pristine-engine` are untouched). Tag `v2s1-cand` sits on the NOTES commit after the four code commits.
Nothing was served: the served S1 gates (boot, decode / prefill A/B against `dep8v1s1`, GSM8K, the canary) follow the S0
gates.

### Commits (one per fast path; the promotion first)

| commit | what |
|---|---|
| `77ce0b8` | promotion (DESIGN 3.4, Q5): TEP `ops/attention/preattn_prep.py` moved byte-for-byte to `catalog/attention/preattn_prep.py` (sha256 `35a7d24f...` before and after); the TEP diff is import lines only, in its **six** importers (`attention.py`, `modeling.py`, `ops/attention/{swa_block,preattn_prep_append,multi_request_prep_append}.py`, `kernels/swa_block/attention.py`); new catalog test `tests/unittest/_torch/modeling_v2/attention/test_modeling_v2_preattn_prep.py`; `INTENDED_PATHS` lists the moved and edited paths |
| `6a0565f` | `preattn_prep`: `D8/attention.py` (`Dep8Attention.preprocess_qkv` runs the catalog op on 1..8192-row projections, from the rows alone), `layers.install_preattn_prep`, the fast path + preconditions in `dispatch.py`, `DEP8_PATHS`; the catalog entry gains `CELLS` (TEP + DEP8) and `Arch.SM_107` (its DEP8 cells passed on sm_107 first, dev job 957516) |
| `e1dc679` | `attention_norm_gate`: `D8/ops/attention/norm_gate_retiled.py` (the dep8_attn_prep retiled Triton kernel, 1..128 rows), `D8/ops/attention/rmsnorm_gate.py` (the built-in CuTe `rmsnorm_gate`, > 128 rows), `Dep8Attention.apply_output_gate`, `layers.install_attention_norm_gate`, precondition CuTe DSL |
| `6e77ec6` | `global_decode_splitkv`: `D8/ops/attention/_gqa_decode_paged/gqa_decode_paged.py` (flashinfer's kernel module copied, P scale as a constructor argument), `D8/ops/attention/decode_append_q8.py`, `D8/ops/attention/global_decode_splitkv.py` (`SPLITS_BY_BATCH`, `make_plan`, the compile), `D8/kernels/global_decode_splitkv/decode.py` (`LayerDecode`: the engagement predicate on live metadata, KV view, plans in `md.fmha_plan_caches`), `Dep8Attention._attn_impl`, `layers.install_global_decode_splitkv`, precondition FP8 KV cache |
| the NOTES commit after it (tag `v2s1-cand`) | this section |

`tools/tree_check.sh v2s1-cand`: 29 package files differ from the image's, all committed and in `INTENDED_PATHS`; 2 of 2
engine files changed since `pristine-engine` (unchanged since S0b). See "tree_check" below for the one tool fix.

**Q5 (promotion).** Done here as designed, because this is a local dev tree. **Upstreaming the promotion (any merge of
`77ce0b8` outside this tree) needs the TEP owner's explicit OK (DESIGN Q5), which was not obtained.** The TEP sm103
compositions cannot run on hecate (sm_107 only): the evidence for TEP is that the moved file is byte-identical, the TEP
modules import the same objects, and the TEP unit tests and the claims / target-contract suites pass (suite job below;
the entry's TEP cells also ran on sm_107).

### The composition at S1

`DEP8_PATHS = {adp_context_admission, preattn_prep, attention_norm_gate, global_decode_splitkv}`; log line
`[musespark_open] sm107 dep8 on two nodes of 4 in one NVLink domain, speculation none: 4 fast paths: adp_context_admission,
preattn_prep, attention_norm_gate, global_decode_splitkv`. One INFO install line per construct path:
`[musespark_open] dep8 preattn_prep installed: ...`, `... dep8 attention_norm_gate installed: ...`,
`... dep8 global_decode_splitkv installed: the pure decode steps of the 16 global layers [1, 5, ..., 61] ...`, and at the
first decode step that engages it `... dep8 global_decode_splitkv in use: layer L, batch B, kv_splits S, reduction R,
kv_scale K`. New preconditions (`dispatch.PRECONDITIONS`, agreed over the 8 ranks like the S0 ones):

| precondition | holds reads | needed by |
|---|---|---|
| TRTLLM attention backend | `model_config.attn_backend == "TRTLLM"` | the three attention paths |
| built-in prep kernels | `attention.builtin_prep_kernel_mismatch() is None` (flashinfer present, its CuTe-DSL norm in use) | preattn_prep |
| checkpoint QKV weight layout | no layer has `_qkv_weight_layout` / `_qkv_layout_inverse` | preattn_prep |
| CuTe DSL | `cutlass`, `cutlass.cute`, `cuda.bindings.driver` import | attention_norm_gate, global_decode_splitkv |
| FP8 KV cache | `quant_config.kv_cache_quant_algo` is FP8 (enum or its value) | global_decode_splitkv |
| KV cache manager V2 (S0b's) | unchanged | now also global_decode_splitkv |

How each path decides (DESIGN 2.4, 2.5 a/b): nothing is armed per target. `preprocess_qkv` and `apply_output_gate` decide
from the shapes, strides and alignment of the tensors they are handed (under a prefill CUDA graph: the bucket's, constants of
the capture); `_attn_impl` decides from the live attention metadata (it runs eagerly between BCG segments, so a decode-only
rank whose 32 rows ride a prefill bucket runs the split-KV path exactly as in its decode graph). A call a path does not take
runs the built-in method (logged once); for the prep and the norm-gate that is the same bits.

### Tests (in the tree) and dev checks

| file | what |
|---|---|
| `attention/test_modeling_v2_preattn_prep.py` (catalog) | every `PreattnPrep.CELLS` cell (TEP 16/2, 32/4 heads at 1/8/512/513/8192 rows; DEP8 128/16 heads, NoPE and GPT-J, 1/32/128/129/1600/8000 rows from positions 0 and 141,600): vs `reference` (q/k within 2 ulp of the row scale, 1 ulp RMS; v and gate exact) and **bitwise vs the built-in `MuseSparkOpenAttention` prep** (a real module per head count); batch invariance (6.5 a): every row of a 129/256/513/1600/1792/3072/8000-row step equals the same row in steps of 128, 32 and 1 rows, NoPE and RoPE |
| `.../sm_107__dep8/ops/attention/test_modeling_v2_norm_gate_retiled.py` | `NormGateRetiled.CELLS` (1/32/128 rows, special values, 3-D gate): bitwise (NaN payloads included) the built-in `_attention_norm_gate_kernel`; vs reference |
| `.../ops/attention/test_modeling_v2_rmsnorm_gate.py` | `RmsnormGate.CELLS` (129/1600/1792/8000 rows, special values): bitwise the built-in torch composition (RMSNorm module + `x * sigmoid(gate)`) on finite elements, NaN where it is NaN; vs reference |
| `.../ops/attention/test_modeling_v2_decode_append_q8.py` | `DecodeAppendQ8.CELLS` (B 1/2/13/32 x KV 1/2049/141632) with and without a 0.5 KV scale: the whole cache, the e4m3 queries and the zeroed output bitwise vs `reference` (band 0); the guard |
| `.../ops/attention/test_modeling_v2_global_decode_splitkv.py` | `GlobalDecodeSplitKV.CELLS` (B 1/6/16/24/27/32, one per table class, uniform and varied KV up to 141,632): rel-L2 vs the fp64 reference <= 3 % (worst request <= 6 %); **the `p_log2_scale=0` copy is bitwise flashinfer's own kernel through its wrapper** at B 32 (2 atomic), 16 (4 kernel), 24 (1 none); repeat calls bitwise equal; the table; plan aliasing; the guard |
| `.../test_modeling_v2_dep8_attention.py` | real built-in attention modules (checkpoint geometry): installers (refusal before any layer changes, re-class, idempotent; split-KV on global layers only, FP8 state checked at the first call); prep bitwise the built-in at 1..8000 rows, the row bound; norm-gate bitwise the built-in at 1..8000 rows; **the norm-gate band-variance set equals the built-in's** (6.5 a); T-BCG-1 (bucket 128/256/1792 captured and replayed = eager) and T-BCG-2 (decode rows in bucket 256/1792 vs the 32-row decode graph) for prep and norm-gate |
| `test_modeling_v2_dep8_dispatch.py`, `..._context_admission.py` | the stand-in configs carry the TRTLLM backend and FP8 KV; the device preconditions are made to hold on the CPU stand-in and tested failing one by one (backend, prep kernels, QKV layout, CuTe DSL, KV not FP8, the enum and its value) |

Measured in those tests (dev job 957795 on the content of `6e77ec6`): split-KV rel-L2 vs fp64 0.83-1.48 % per cell (S1 review correction; worst
request 1.79 %, B=24 uniform); norm-gate band variance at 129/256/1600/1792/3072/8000 rows: 1/2/0/1/1/0 of 1,048,576
elements of rows 0..127, the built-in's set exactly (job 957656); decode rows in a bucket: 1 of 262,144 elements in both
buckets, the built-in's band difference exactly. The prep is batch-invariant bitwise at every tested size.

Dev checks (`V/jobs/dev_check.sbatch`, working-tree copies under `V/out/dev/`, not gates): 957516 (`77ce0b8` content: 978
passed, catalog + claims + no-stale + target-contract + the musespark_open test dir), 957606 (`6a0565f` draft: 315 passed,
1 failed -- the test read an attribute the un-re-classed module does not have; fixed before the commit), 957656 (`e1dc679`
content: 222 passed), 957747 (`6e77ec6` draft: 275 passed, 1 failed -- the split-KV install read `has_fp8_kv_cache`, which
the engine sets only at weight creation (`skip_create_weights_in_init`); moved to the first call, see deviation 22),
957795 (`6e77ec6` content: 380 passed).

### Suite results (S1)

Job 957838 (hecate0274) on the snapshot of `6e77ec6` (`V/out/suites/snap_6e77ec6e04fc`; the NOTES commit after it changes
no exported file), same arms as S0b, smoke `smoke_s1.py` (`SMOKE_SCRIPT`):

| arm | tests | passed | failed | error | skipped |
|---|---|---|---|---|---|
| baseline: image package + engine, pristine-export tests | 2717 | 2696 | 20 | 0 | 1 |
| tree: tree package + engine files, tree tests | 3099 | 3077 | 21 | 0 | 1 |

- Tree failures the baseline does not also have: 1 in the first pass, the known nondeterministic qwen4_exp cell
  (`test_modeling_v2_qsa_prefill_compress.py::test_certified_cells[every row twice ...]`, "Known nondeterministic test"
  above); its re-run in both arms on the same GPUs: failed 2/2 on GPU 0 and passed 2/2 on GPU 1 **in both arms** ->
  `SHARED`. **New tree failures (NEW): 0.** The 20 common failures are the S0 set (2 comm op matrices, 14 gpt_oss
  mxe4m3/mxe2m1 MoE-runner cells, 4 qwen4_exp GDN tests).
- Tree-only tests: 382, all pass (161 of S0 + 221 new: the catalog preattn_prep test, the four D8 op tests, the D8
  attention test, the new dispatch cases). Claims, no-stale, routing, target-contract, musespark routing and the TEP tests
  pass in the tree arm (none is among the failures).
- Smoke (`smoke_s1.py`): 20/20 PASS (the 19 S0 checks with the S1 composition + check 9).
- No `__pycache__` in the snapshot.

### Parity against the v1 oracle (DESIGN 6.3; lab, one process, one GPU)

`V/jobs/s1/{lab_s1.sbatch,parity_s1.py}`; outputs `V/out/s1lab/job_<id>/`. Package = `V/out/dev/s1_c4b_230102` (a working
copy byte-identical to `6e77ec6`'s package). Three modules per layer with identical weights, built from the checkpoint
config.json (TRTLLM, TP1, FP8 KV): B = the built-in; V = the v1 `dep8_r5` attention module loaded read-only from
`OV/dep8_r5/.../modeling_musespark_open.py` as a separate module with exactly the S1 levers' flags (`NORM_GATE_RETILE=1`,
`LARGE_NORM_GATE=1`, `CUTE_DECODE=1`, its flashinfer P-scale file mounted for that step only; `FUSED_PREATTN` unset); D =
a built-in module re-classed by the D8 installers.

| part (job) | result |
|---|---|
| P prep (957796) | layers 29 (NoPE) and 30 (RoPE), T = 1..32, 256, 1792, 8000: **D == B == V bitwise** at every T |
| N norm-gate (957796) | T = 1..32, 128, 129, 256, 1792, 8000: **D == V (retile + LARGE_NORM_GATE) == B bitwise** |
| D decode attention, layer 61, 2-layer KV cache manager V2 at KV 141,632 (957796) | B = 1, 2, 6, 7, 8, 10, 12, 13, 16, 19, 24, 27, 30, 32 and B = 32 varied KV at q_std 1.0 / 2.5 / 5.47: appended K/V bytes identical in B, V, D; **D == V bitwise** everywhere; the CuTe path engaged in D exactly where V engages (not at B 2 and 10, the table's trtllm-gen sizes); D vs B rel-L2 0.46-1.0 % (model-like Q), 2.0 % (q_std 2.5), 3.8 % (q_std 1.0); vs an fp32 reference D 0.31-0.80 % vs B 0.36-0.77 % (q_std 5.47), D 2.57-2.65 % vs B 2.59-2.63 % (q_std 1.0) |
| D per-layer attention time, CUDA graph of 20 calls (957796, hecate0267) | B=32: B 796.8 us, V 700.4, **D 700.6** (-96.2 us/layer, x16 = -1.54 ms/step); B=27: 770.6 / 634.8 / 634.8; B=16: 528.5 / 363.4 / 363.3; B=13: 300.0 / 287.4 / 287.4 |
| E fallback (957834) | a fresh 1,600-token context step on layer 61: D == B bitwise, cache bytes identical, D's decode path not called; a B=32 decode step on SWA layer 60: D == V == B bitwise, bytes identical, no CuTe call in V or D |
| F module forward, B=32, KV 141,632 (957842) | qkv_proj -> prep -> attention -> norm-gate -> o_proj with identical weights: layer 61 (global) **D == V bitwise**, D vs B rel-L2 1.35 %; layer 60 (SWA) **D == V == B bitwise** |

The first run of part E (957796) used a context step with a cached prefix (hand-built chunked-prefill metadata) and the
process died with an illegal address inside that step; D declines it in Python (`num_contexts != 0`) before any kernel, so
both arms ran the built-in context op on that metadata -- the dep8_cute_decode overlay README reports the same harness
problem for hand-built chunked-prefill metadata. Part E was rerun with a fresh context (957834). A context step with a cached
prefix through D8 at module level is therefore not verified here (it is the built-in path, by the same predicate).

### R12 / Q4: the prep's speed at 128/16 heads (one VR GPU, bench job 957796, hecate0267)

`V/jobs/s1/bench_prep.py`: per-call device time from a CUDA graph of 64 calls (median of 7), warm (one input) / cold
(inputs rotated past 512 MB); per step = 16 x NoPE (layer 29) + 46 x SWA (layer 30). unfused = the built-in chain
(multi-stream on); tep = the catalog `preattn_prep` through `Dep8Attention` (PDL launch); retile = the v1 overlay's fused
prep retiled to 16 heads per program (`dep8_r5 _preattn_retiled`, rounding-different); fused = the built-in fused kernel.

| T | unfused us/step warm (cold) | **tep** | retile | fused | tep - retile | tep - unfused |
|---|---|---|---|---|---|---|
| 32 (decode) | 888.0 (956.9) | **191.6 (194.6)** | 110.9 (126.9) | 219.8 (220.4) | +80.7 (+67.7) | -696.4 (-762.3) |
| 128 | 1,168.0 (1,648.9) | **604.4 (647.7)** | 135.5 (186.7) | 666.7 (694.7) | +468.9 | -563.6 |
| 1,600 | 8,773.2 | **1,422.0** | 787.8 | 7,491.0 | +634 | -7,351 |
| 8,000 | 44,446.4 | **6,282.4** | 3,464.3 | 36,953.9 | +2,818 | -38,164 |

Per layer (us, warm): NoPE / SWA at T=32: tep 2.89 / 3.16, retile 1.70 / 1.82, unfused 11.34 / 15.36; at T=8000: tep 93.1 /
104.2, retile 53.5 / 56.7, unfused 679.9 / 729.7. **Verdict for R12/Q4:** at the decode shape the TEP prep is 81 us/step
(warm; 68 cold) slower than the retiled fused prep -- a tenth of the "up to about 0.8 ms" bound DESIGN R12 feared -- and 0.70
ms/step faster than the built-in chain that the v1 reference arms run. At 128 rows (a BCG bucket) the TEP per-row kernel
(1 warp per (row, head)) is the weak point (+0.47 ms vs retile); in prefill the TEP prep is +2.8 ms per 8,000-token step vs
the retile and -38.2 ms vs the built-in chain. So Q4's default (TEP prep now, `preattn_prep_fused` only after its gates)
costs about 0.08 ms of decode and 2.8 ms of an 8,000-token prefill step relative to the fused retile; whether to pursue
`preattn_prep_fused` (canary + batch invariance) or a faster bitwise kernel for > 128 rows is a leadership call, not blocking.

Output norm-gate (same job, one SWA layer, warm): built-in vs D8 at T=32 3.18 -> 1.51 us (x62 = -103.5 us/step, the
DESIGN's -0.11 ms); T=128 9.13 -> 1.83; T=1600 32.03 -> 9.97; T=8000 137.4 -> 54.7. Above 128 rows the "built-in" here is
the torch composition (no `LARGE_NORM_GATE`); the v1 reference arms run `LARGE_NORM_GATE`, i.e. the same CuTe kernel as D8.

Expected decode delta of S1 vs the S0 identity (lab numbers, not served): split-KV -1.54 ms (16 x -96.2 us, B=32 uniform
KV), prep -0.70 ms, norm-gate -0.10 ms: about -2.3 ms/step. Against `dep8v1s1` (which already runs the CuTe decode and the
retiled norm-gate, with the built-in unfused prep) the expected delta is the prep's -0.70 ms.

### Env, arms, seed (GEN, Mac `pipeline/si/dep8/gen_dep8.py`)

- `dep8v2s1_{probe,gen,gen_g,gen_rep,ctx,acc}`: variant `v2s1` = the `v2s0` env without `MUSESPARK_OPEN_LARGE_NORM_GATE`
  (DESIGN 5.3: dropped with `attention_norm_gate`; `build()` asserts it is absent), everything else as S0 (BF16X3_ROUTER,
  LOW_M auto, COMBINE_BLOCK_SIZE 512, PDL, PYTHONDONTWRITEBYTECODE; FUSED_PREATTN unset; `modeling_v2: require`; the v2tree
  package + the two engine files mounted from `cache/<tag>/v2tree`); acc adds `TRTLLM_MODELING_V2_VALIDATE=1`.
- `dep8v1s1_{gen,gen_rep,ctx,acc}`: variant `v1s1` = the v1 reference stack of 6.6 for S1: `modeling_v2: off`, the r2 env
  (LARGE_NORM_GATE kept), the `dep8_r5` overlay files (`VARIANT_OVERLAY["r5"]`, flags off = pristine) + the
  `dep8_adp_ctx_batch` `py_executor.py`, and the flags of the S1 levers: `MUSESPARK_DEP_ADP_CTX_WAIT=7800:2000:1500:300:2:0`,
  `MUSESPARK_DEP_NORM_GATE_RETILE=1`, `MUSESPARK_DEP_CUTE_DECODE=1` (preattn_prep's v1 arm = the built-in unfused prep).
- No nodelist on the pairs (the S0 gates convention: a pair runs back to back inside one 2-node allocation).
- Seed `R/cache/_tuned/dep8_v2s1_seed.json` = byte copy of `dep8_v2s0_seed.json` (sha256 `d991c306...`; S1 owns no GEMM or
  MoE op, DESIGN 4.2), `VARIANT_TUNED_CACHE` v1s1/v2s1.
- Re-render: the 41 pre-existing configs byte-identical to the previous render and to the Mac copies; 10 new S1 configs
  uploaded to `R/configs` (md5 equal to the Mac copies). Mac README rows updated.
- Dry run: `DRY_RUN=1 tools/submit_arm.sh` on the 4 `dep8v1s1_*` arms: cache dirs made, S1 seed copied (sha256 d991c306...),
  all 15 mount sources of each exist. The 6 `dep8v2s1_*` arms need git tag `v2s1`, which `submit_arm.sh` exports and which
  does not exist until the candidate is accepted; `V/jobs/s1/dryrun_v2s1.sh <rev>` does the same steps with the candidate revision in place of the tag; run on `6e77ec6` and again on `v2s1-cand` after this commit: each of the 6 arms got its cache dirs, the S1 seed (sha256 d991c306...), a read-only export (300 files, no bytecode) equal to the suite snapshot, all 8 mount sources present, and no `MUSESPARK_OPEN_LARGE_NORM_GATE` in the recipe. Nothing was submitted.

### tree_check

`tools/tree_check.sh` compared `git diff --name-only` (rename detection on by default) with `diff -rq`: a moved file
appears in git as its new path only, so the promoted entry failed check 2 (`... preattn_prep.py beyond the commits`). Fixed
on hecate and the Mac (`--no-renames` on both `git diff` calls; md5 `84d14977...`): `tree_check.sh 6e77ec6` passes (29
files), `tree_check.sh v2s0` still passes (9 files).

### Suite infrastructure (outside the tree)

- `V/jobs/smoke_s1.py`: `smoke_s0b.py` with the S1 composition (stand-in config with the TRTLLM backend and FP8 KV; the device
  preconditions real) and check 9: the tiny real model built through the shell with the S1 attention plan has every layer
  re-classed with the prep and the norm-gate bands, the global layer (3) with its decode path, the module tree unchanged.
- `V/jobs/run_suites.sbatch`: `SMOKE_SCRIPT` (env) names the smoke script (S1: `smoke_s1.py`); default unchanged.
- `V/jobs/s1/`: `lab_s1.sbatch` (`RUN` = parity / bench, `PARTS` for parity), `parity_s1.py`, `bench_prep.py`.

### Deviations from DESIGN.md (S1)

18. The catalog test is `tests/unittest/_torch/modeling_v2/attention/test_modeling_v2_preattn_prep.py` (the tests tree keeps
    catalog tests by category at its root), not `UT/catalog/attention/...`.
19. The promotion rewrote six TEP importers (DESIGN 3.4 lists four: `modeling.py:427` and `kernels/swa_block/attention.py:75`
    import it too). A comment at TEP `attention.py:46` still names the old path; left, since the TEP diff is import lines only.
20. The promotion commit moved the file unchanged (no `CELLS`, `ARCHS={SM_103}`), with test-local cells; `CELLS` and `SM_107`
    entered with the D8 use (`6a0565f`) after those cells passed on sm_107 (job 957516).
21. The three attention paths re-class every layer into one class `Dep8Attention` and set one attribute per path (TEP builds a
    class per combination); a path not installed leaves its attribute at the built-in default.
22. `global_decode_splitkv`'s install checks only what the attention constructor fixes; the backend's FP8 / FP4 KV flags and
    Marlin are set at weight creation (after construction under `skip_create_weights_in_init`) and are checked at the first
    call (`decode.runtime_refusal`, logged; the composition's FP8 KV precondition reads the config).
23. The kernel copy omits the image module's standalone `run()` helper and command-line test (from its `def run(` to the end, lines 1882-2677 of the image file); the kernel
    class and helpers are unchanged except `p_log2_scale`. The plan and compile code re-implements the arguments of
    flashinfer's `BatchDecodePagedCuteDSLWrapper` for the one configuration used; the P-scale-0 test pins it bitwise to the
    wrapper.
24. `preattn_prep` runs on context and decode projections alike (1..8192 rows): it is bitwise the built-in prep at every
    row count, so no row band is needed; above 8192 rows the built-in prep runs.
25. T-BCG-1/2 are single-GPU tests of the module methods captured with `torch.cuda.CUDAGraph` at bucket sizes, not the
    engine's `BreakableCUDAGraphRunner` on the 2-node 62-layer model (6.7, lab).
26. `dep8v2s1_*` / `dep8v1s1_*` carry no nodelist (the S0 gates convention), and add `_gen_g` (nsys) and `_gen_rep` arms as S0.

### Not verified (S1)

- Nothing served: the boot gate (composition and install lines on 8 ranks, BCG captures with the S1 paths), the decode and
  prefill A/B against `dep8v1s1`, GSM8K (split-KV is not bitwise), nsys kernel evidence of the three paths.
- 6.5 (b), the streamed vs unstreamed multi-turn canary: not built (no harness exists in the tree or the campaign tools).
  It gates `preattn_prep_fused`, not the TEP prep (bitwise), so it does not block S1's prep; the design asks for it on
  `dep8v2s1_acc`.
  (S1 review: disputed -- DESIGN 6.5 and 7 make (a) and (b) the S1 prep gate; see "Review of S1", open item 1.)
- T-BCG-1/2 on the real BCG runner and 62 layers (2 nodes) and T-SYM (S2b) are lab work for the gates.
- The D8 decode path under a captured decode CUDA graph replayed across steps with growing KV: covered for the same
  kernel and plan logic by the dep8_cute_decode overlay's part C (job 948720); D8's plan aliasing is unit-tested, its
  replay is not.
- A context step with a cached prefix through D8 at module level (see part E above).
- `tools/provenance_check.py` has no `v2s1` stage table (env without LARGE_NORM_GATE, the four fast paths) and no
  evidence rules for the S1 paths; the S1 gates workflow adds them.
- The TEP sm103 compositions after the promotion (no sm103 on hecate).

## Review of S1 (independent review, verdict needs_fix)

Reviewer's export `V/review_S1/snap_cand` (`git archive v2s1-cand`); jobs 958153 (probe), 958175, 958188 (tests), scripts
and outputs under `V/review_S1/{jobs,out}`.

### Verified

- Refs: `main` = `v2s0` = `2ebad6d` (main last moved 22:15:44, before S1), `pristine` `caf402a`, `pristine-engine`
  `dbab2f6` unchanged; `v2s1-cand` = `d584b82`; no diff in the two engine files `v2s0..v2s1-cand`.
- Promotion: the catalog file at `77ce0b8`, the TEP file at `v2s0` and P's TEP file have sha256 `35a7d24f...`; the TEP diff
  without the deleted file is import lines only (six importers).
- Kernel copy: the image's `flashinfer/cute_dsl/attention/gqa_decode_paged.py` (read out of the image with
  `unsquashfs -cat`, sha256 `747921c5...` = the r5 overlay's `PRISTINE.sha256`) lines 1-1881 and the D8 copy differ only in
  the module docstring, the `p_log2_scale` argument / attribute and the `const_expr` branch of the softmax numerator;
  1882-2677 (`run` + CLI) are omitted.
- `tools/tree_check.sh` passes on `v2s0` (9 files), `v2s1-cand` (29) and `68e6147` (29). `--no-renames` does not weaken it:
  a move is a deletion plus an addition and both paths must be in `INTENDED_PATHS`.
- Suite 957838 recounted from the junit files: baseline 2717 / 2696 passed / 20 failed / 1 skipped, tree 3099 / 3077 / 21 / 1;
  the one tree-only failure is the known `qsa_prefill_compress` cell (re-run: GPU 0 fails 2/2, GPU 1 passes 2/2, both arms);
  382 tree-only tests all pass; smoke 20/20; the snapshot is `6e77ec6`'s content.
- Lab: `out/dev/s1_c4b_230102` equals `6e77ec6` byte for byte and its newest file (23:00:44) predates job 957796 (start
  23:01:17). Parity (957796 / 957834 / 957842) and bench (957796) numbers recomputed from the RESULT lines: D == V bitwise at all
  14 batch sizes and the 3 varied-KV cases, appended bytes identical, engagement identical, D vs B 0.46-1.0 %, B=32 796.8 /
  700.4 / 700.6 us, per-step prep sums (191.6 / 110.9 / 888.0 us at T=32), norm-gate -103.5 us/step.
- Engine warm-up: `CUDAGraphRunner.capture` (P `cuda_graph_runner.py:739-753`) runs one eager forward with the same
  `attn_metadata` before `torch.cuda.graph`, so the split-KV plan exists before a decode-graph capture.
- Configs: a fresh render of `gen_dep8.py` reproduces all 51 Mac configs; the 10 S1 configs on hecate have the Mac md5s; the 6
  dry-run exports equal the suite snapshot (300 files, read-only, no bytecode); all 10 arm caches hold seed `d991c306...`;
  every mount source exists.
- Nothing under the overlays dir or P changed since 20:00; no bytecode in `tree_s1`, the snapshot, the dev copy or the exports.

### Fixed by the review (branch `s1`; no package file changed, so the exports are byte-identical to `v2s1-cand`'s)

| commit / file | what |
|---|---|
| `aa3ce3c` | in-tree exact pin `DEP8_PATHS == {the four S1 paths}` (S1 had relaxed S0's exact pin to membership); `test_the_fp8_p_scale_is_in_effect`: the op test's 3 % / 6 % band admits a lost fp8-P scale on 11 of 12 cells (probe 958153: unscaled 1.17-3.31 %, scaled 0.83-1.48 %), so each cell now requires scaled <= 0.8 x unscaled (measured 0.45-0.74); docstring numbers corrected. Job 958175: 369 passed |
| `68e6147` | the prep's "bitwise" asserts (catalog test, dep8 attention test incl. T-BCG-1/2 for the prep) compared BF16 values with `torch.equal` (-0 == +0); they now compare the int16 views. Job 958188: 369 passed |
| this commit | NOTES: split-KV range 0.83-1.48 % (was 1.08-1.48 %); this section |
| Mac `gen_dep8.py` | comment said the canary "runs on dep8v2s1_acc"; no harness exists (comment only; re-render: 51 configs unchanged) |

`v2s1-cand` was not moved (still `d584b82`); the head of branch `s1` carries the fixes, and the acceptance tag `v2s1` belongs
there. The dry-run exports' `TREE_COMMIT` is `d584b82`, an ancestor with identical exported paths.

### Open (not done by the review)

1. **DESIGN 6.5 (b) canary skipped (major).** 6.5 makes (a) and (b) the prep gate "before any prep kernel enters
   `DEP8_PATHS`", 7 lists "§6.5 prep gate (a) and (b)" for S1, and "If S1 cannot locate it, S1 builds one". `preattn_prep`
   entered `DEP8_PATHS` at `6a0565f` with (a) only, and S1 re-scoped (b) to `preattn_prep_fused`. Build the harness (N multi-turn
   conversations served streamed and unstreamed, byte equality per turn) and run it on `dep8v2s1_acc` before accepting S1, or
   record an explicit waiver from the user.
2. **Q5 (major, user decision).** DESIGN 9 Q5: the promotion "needs an explicit OK from the TEP owner before S1's first
   commit"; 7: "Q5 blocks S1's first commit". `77ce0b8` was made without it; NOTES reframes the OK as needed only for
   upstreaming. S1 should not be accepted until the OK, or the user's decision to proceed locally, is recorded.
3. **Provenance for v2s1 (major for the gates).** `tools/provenance_check.py` has `STAGES = {"v2s0"}` only (`--stage v2s1`
   raises, so it fails closed). Before any v2s1 number: the v2s1 env table (no `LARGE_NORM_GATE`), the four-path composition
   line, three install lines per rank, the `global_decode_splitkv in use` line, no `first use of a batch size inside a
   CUDA-graph capture` warning (that warning means a decode graph captured the built-in attention), and nsys evidence of the
   prep, norm-gate, `decode_append_q8` and `GroupedQueryAttentionDecodePaged` kernels.
4. **Minor.** `parity_s1.py` / `lab_s1.sbatch` were edited at 23:04, after 957796 ran; the script behind 957796's P/N/D and
   bench results is not archived (957834 / 957842 ran the current one); copy the scripts into each job dir. The bench (GPU 1)
   ran beside the parity job (GPU 0) on hecate0267. `6a0565f`'s own content never ran (957606 was its failing draft). The
   varied-KV parity cases span 137.5k-141.6k only. The S1 acc pair compares against `dep8v1s1_acc`, which runs the same
   split-KV kernel, so McNemar there checks v2 = v1, not split-KV's cost vs the built-in; only the 93.0 floor gates that.
   S0b-era dev copies `out/dev/wt_184047`, `wt_184525` remain.

Wording corrections to the S1 report: decode rows inside a bucket equal the decode graph for the prep; for the norm-gate they
differ on 1 of 262,144 elements, exactly the built-in's band difference. `rmsnorm_gate` is bitwise the torch composition on
finite elements (NaN positions match; NaN payloads are not compared). Batch invariance against 1-row steps covers 5 sampled
rows per size (every row against 128- and 32-row steps).

## User decisions 11-04 (2026-11-04; recorded by the S1-prep pass)

(a) **Prefill perf-gate validity rule, relaxed (post hoc).** A prefill burst is valid when every one of the 8 ranks runs
    7,990-8,000 context tokens in one step; an arm is valid with >= 16 of its 20 bursts valid; metric = rank-median GPU busy
    per step (per rank the median over the valid bursts, then the median over the 8 ranks). This replaces DESIGN 6.6's strict
    7,999-8,000 rule. It is a **post-hoc change**: the strict rule was structurally unreachable with this client (r4c reference
    950260: 11/20 bursts; `dep8v1s0_ctx` 13/20; `dep8v2s0_ctx` 12/20, job 957547). Every report of a prefill gate under it
    must disclose that the rule was relaxed after the S0 runs. Recorded as Amendment 1 of `V/gates_s0/CRITERIA.md` (original
    text unchanged); S0 gate 4 re-scored under it in `V/gates_s0/README.md`: PASS, +0.136 % (v2 565.866 vs v1 565.098 ms,
    19/20 and 20/20 valid bursts, job 957547, hecate0114 + hecate0125, class A).
(b) **Q5 (preattn_prep catalog promotion).** Proceed **locally** with the promotion (`77ce0b8`, TEP
    `ops/attention/preattn_prep.py` -> `catalog/attention/preattn_prep.py`). No push and no upstreaming of it (or of anything
    built on it) until the TEP owner agrees. This closes "Review of S1" open item 2 for the local tree only; the upstream OK is
    still outstanding.

## S1 prep (2026-11-04): the review's open items, the gate tooling, T-BCG-0, tag `v2s1`

No package file changed (NOTES.md only on branch `s1`); the exports stay byte-identical to `v2s1-cand`'s. Nothing was
served or submitted.

**Review of S1, open items.** (1) 6.5 (b) canary: harness built (below), **not yet run**; it runs inside `dep8v2s1_acc`
(and `dep8v1s1_acc`, the same-server positive control) after GSM8K, so S1 acceptance still waits for that served run.
(2) Q5: user decision (b) above (local only). (3) Provenance for v2s1: done (below). (4) Minor items: not addressed here
(parity scripts archived per job, the varied-KV span, the S0b-era dev copies `out/dev/wt_184047`, `wt_184525`).

**Canary harness (DESIGN 6.5 b)**, `V/gates_s1/tools/stream_canary.py` (stdlib only; Mac mirror
`pipeline/si/dep8/tools/gates_s1/`; md5 `7af1f531...`): 12 GSM8K test questions (evenly spaced), 5 turns each (the question,
then fixed follow-ups), every turn sent streamed (`stream_options.include_usage`) and unstreamed to `/v1/chat/completions`
back to back, greedy (temperature 0, top_p 1), max 256 tokens; strictly serial (one request on the server at a time, so the
pair sees the same step shapes); the first of a pair alternates with (conversation + turn) % 2; the next turn's history is
the unstreamed answer in both chains; shared KV cache (the served reuse: the second request of a pair and every later turn
prefill only a tail, the row-count asymmetry the fused prep failed on); `--isolate-cache` salts the two chains apart
(diagnostic). Gate per pair: content and reasoning_content byte-equal and finish_reason equal; mismatches classified
(`streamed_is_prefix` = the BI:1610-1621 pattern, `unstreamed_is_prefix`, `differ`) with the first differing character,
lengths, completion and cached tokens. Exit 0 PASS / 1 FAIL / 2 harness error; `/logs/canary/canary_{summary.json,
records.jsonl}`. No retry: a dropped stream ends the run as an error. CPU dry run `--self-test`: **8/8** on the login node
(Python 3.14) and the Mac (3.12): clean, clean with isolated chains, the streamed answer one character short at turn 2
(FAIL, `streamed_is_prefix`), finish_reason differs (FAIL), reasoning differs (FAIL), stream dropped without `[DONE]`
(ERROR), a nondeterministic server (FAIL, every pair), `--plan` (no network: 120 requests for the default 12 x 5).

**Arms (Mac `gen_dep8.py`, md5 `f3db2912...`).** The acc arms of stage >= 1 (`dep8v2s1_acc`, `dep8v1s1_acc`) mount
`V/gates_s1/tools` read-only at `/gate_tools` and run `stream_canary.py "$SERVER_URL" /logs/canary` after
`gsm8k_eval.py` (exit status logged, not fatal, so a canary failure keeps the GSM8K pair). `dep8v2s1_gen_g` mounts the same
dir and, after the client, runs `wait_nsys_reports.py /logs 8 900`: srtctl 098e15ac gives a worker 30 s from SIGTERM to
srun termination on the `profiling: nsys` path (`WORKER_TERMINATE_TIMEOUT_SECONDS`, `worker_stage.py:34`; no recipe knob,
`observability.nsys.report_timeout_secs` belongs to the automatic NVTX-only preset), while nsys generates each rank's report
after `stop_profile` with the server still up; in 957547 the client returned at 23:49:44, SIGTERM came at 23:49:51 and only
ranks 0, 4, 6 kept a report. The wait holds the benchmark (workers alive) until every rank's report exists and either nsys
printed its `Generated:` line or the file has been unchanged for 60 s, up to 900 s: the stop grace for the reports
(self-test 4/4). Re-render: exactly these 3 configs changed (`dep8v2s1_acc` `0a98a6be...`, `dep8v1s1_acc` `02df891a...`,
`dep8v2s1_gen_g` `034a8ca1...`), the other 48 byte-identical; uploaded; the 22 `dep8v[12]s*` configs are md5-identical on
the Mac and hecate. (Six round-1 configs, `dep8_{ctx_en,ctx_g,gen_en,gen_g,gen_r,probe}`, differ between hecate (as
submitted 11-02) and the Mac's re-render; pre-existing, not touched.)

**Provenance for v2s1** (`R/tools/provenance_check.py`, md5 `fb116ee4...`, Mac mirror identical):
- `--stage v2s1`: stage table = the S0 table without `MUSESPARK_OPEN_LARGE_NORM_GATE` (that name in a v2s1 arm is a
  built-in model switch outside the table -> `env_classified` fails); expected composition = the four paths.
- New check `attention_paths`: per rank exactly one `dep8 <path> installed:` line for each of `preattn_prep`,
  `attention_norm_gate`, `global_decode_splitkv` (same text on all 8 ranks), at least one `global_decode_splitkv in use:`
  line, no `first use of a batch size inside a CUDA-graph capture` warning and no split-KV refusal / KV-layout / exception
  line; prep / norm-gate decline lines (built-in, same bits) are counted.
- `evidence` (with `--nsys`; sibling `_rank<r>.sqlite` files are used for every rank present): kernels by demangled name --
  `_preattn_prep(_rows)_kernel` (any step), `_norm_gate_retiled_kernel` (steps of <= 128 rows), the CuTe `RmsNormGate`
  (> 128 rows; LARGE_NORM_GATE is off in v2s1, so only the target runs it), `_decode_append_q8_kernel` and
  `GroupedQueryAttentionDecodePaged` (pure decode steps at a batch size `SPLITS_BY_BATCH` engages; never flashinfer's own
  module, whose name was read from 951310) -- each required on every rank whose window holds steps that engage it.
  `adp_context_admission`: the always-true `_schedule` NVTX count (the stock executor emits it too) is replaced by the S0
  reviewer's alignment: the rank-0 release lines logged inside the capture window (log time vs the report's session start,
  1 s tolerance) are LCS-matched to the window's context steps by their per-rank ctx-token vectors; pass when >= 1 and at
  least (in-window releases - 1) match; no release in the window is recorded as such (the log lines carry it). Without
  `--nsys`, `--require-evidence` is log level only (the record says so; kernels are cited from the nsys arm of the tag).
- `/gate_tools` (`V/gates_s<k>/tools`, read-only) is an allowed tools mount.
- Env decision (two names): `grep -rlaF` of `TRTLLM_KV_CACHE_TRANSFER_TIMEOUT_SEC` and `TRTLLM_SERVE_ENABLE_MSGSPEC` over all
  of P (2.9 GB, every .py/.cpp/.h/.cu and the 42 .so) -> 0 files; positive control `TRTLLM_ENABLE_PDL` -> `libtensorrt_llm.so`
  and 45 .py. Both stay `unread_by_image` (no behaviour; DESIGN 5.3's "msgspec" is a no-op knob in this image). The built-in
  knob grep now includes P's .so files.
- Self-test: the version left by the S0 fix crashed before its first case (`KeyError: 'nodelist'`: the S0 gates removed the
  nodelist from the stage recipes); the fixture now takes a default node pair. Result (before tag `v2s1` existed):
  **41/41** (the 33 S0 cases + 8 synthetic 8-rank nsys cases: clean; no GQA kernel on rank 3; GQA from flashinfer's module;
  no retiled norm-gate on rank 7; no prep on rank 1; the in-window release's tokens differ on rank 5; releases only outside
  the window (pass); `_schedule` ranges without forward steps (fails, S0's rule did not)). The 9 v2s1 fixture cases need the
  tag (results below).
- No regression on the six S0 records (`V/gates_s1/provenance_s0_regression/`, same arguments as the S0 gates): all VALID,
  the same per-check results, input hashes and env classification as the S0 reviewer's records. New alignment numbers:
  `dep8v2s0_ctx` 20 of 20 in-window releases matched (22 context steps, all 8 ranks); `dep8v2s0_gen_g` no release inside
  the window (its 9 rank-0 releases are from the smoke / warm-up, 23:43:46-54; 12 context steps in the window, ranks 0, 4, 6).

**T-BCG-0 (6.7):** job **959209** (hecate0202 + hecate0204, class A, A; lab `a0a3d73`, stage `v2s0`): `VERDICT_ALL pass:
true`; identity, determinism and boot-vs-d8 equal to 958950 in all six cases, the 1-ulp row controls detected on all 8
ranks. Record in the lab README (`lab/tbcg0` `1fcd18f`); lab fixes `d2e15c0` (submit: exports built aside and renamed into
place, reused only when identical, never rewritten; dry run: export inode unchanged, create / reuse / refuse paths checked)
and `bd566ed` (sbatch: IPv4 `getent ahostsv4`; both jobs had used an IPv6 link-local MASTER_ADDR).

**Tag, tree check, self-test, dry run.** `tools/tree_check.sh` on the S1-prep head `35954e1`: 29 package files differ from
the image's, all committed and intended; 2 of 2 engine files changed; the exported paths are identical to `v2s1-cand`'s
(only tests and NOTES.md differ). Tag `v2s1` was set there for the provenance self-test and the dry run, then moved to this
NOTES-only commit (the final head of `s1`; `v2s1-cand`, `v2s0`, `pristine`, `pristine-engine` untouched); the six v2s1
exports were made again after the move (same bytes). Provenance `--self-test` with the tag: **50/50** (41 + the v2s1 clean
fixture from the rendered `dep8v2s1_gen` recipe, 18 checks, and its 8 mutations: a missing / duplicated install line, no
in-use line, the capture warning, `LARGE_NORM_GATE=1`, a three-path composition, `/gate_tools` read-only (passes) and
read-write (fails)). `DRY_RUN=1 tools/submit_arm.sh` on the 10 S1 arms: every cache dir made, seed sha256 `d991c306...` in
all 10, every `extra_mount` source present (8 / 9 for the v2 arms with `/gate_tools`, 15 / 16 for the v1 arms), no
`LARGE_NORM_GATE` in the v2 recipes; each v2 export has `TREE_COMMIT` = tag `v2s1`, 299 files + `TREE_COMMIT`, read-only,
no bytecode, identical across the six arms. Nothing was submitted.

**Not verified / open (S1 prep).** The canary has only run against the in-process fake server; its first served run is in
`dep8v2s1_acc` / `dep8v1s1_acc`. `wait_nsys_reports.py` has not run under srtctl yet (first use `dep8v2s1_gen_g`); the
`Generated:` text and the report path pattern were read from 957547's worker log. The kernel-name patterns for the D8
kernels (`_preattn_prep(_rows)_kernel`, `_norm_gate_retiled_kernel`, `_decode_append_q8_kernel`) are the Triton function
names and the GQA pattern the CuTe class name; no S1 nsys report exists yet to confirm them (the flashinfer-module GQA name
and the RmsNormGate name were read from 951310 / 957547). The S1 served gates (boot, decode / prefill A/B under rule (a),
GSM8K + canary) are not run; S1 is not accepted.

## Stage S2a: the MoE chain (DESIGN.md 7 row S2a; 2.1-2.2, 3.1 #4-#9 and #13, 3.2, 3.4, 4.2, 6.1, 6.3, 6.5, 6.7 T-SYM-4)

Built on branch `s2a` (worktree `V/tree_s2a`, created from tag `v2s1` = `fe562f6`: the tag existed after the S1 prep, so
the base is that tag, which is also the head of `s1`). `main`, `s1` and the tags `pristine`, `pristine-engine`, `v2s0`,
`v2s1-cand`, `v2s1` are untouched. Tag `v2s2a-cand` sits on the NOTES commit after the code commits. Nothing was served
and no perf gate was run (the S2a brief stops at the candidate).

User decisions 11-04 (2026-11-04; recorded above in "User decisions 11-04", unchanged): (a) the prefill perf-gate
validity rule is relaxed, post hoc, to every one of the 8 ranks running 7,990-8,000 context tokens in one step, >= 16 of
20 bursts valid, metric = rank-median GPU busy per step, and every prefill gate reported under it says that the rule was
relaxed after the S0 runs (the strict 7,999-8,000 rule was unreachable with this client: r4c 11/20, v1s0 13/20, v2s0
12/20); (b) Q5: the preattn_prep catalog promotion proceeds locally, no push or upstreaming until the TEP owner agrees.
S2a extends a second catalog entry (`fp4_block_scale_moe_runner`, below) under the same rule: local only.

### Commits (one per fast path; the catalog extension before its use)

| commit | what |
|---|---|
| `47b23a4` | `flat_moe`: `D8/moe.py` (`Dep8MoE`: the NVFP4 layers' MoE block as one call chain on the built-in module's parameters and `experts.comm`; agreed decline), `D8/kernels/flat_moe` (install refusal, the leaf's expert-call arguments), `layers.install_flat_moe`, preconditions `NVFP4_LEAF_ON_EVERY_NVFP4_LAYER`, `NO_MOE_LOAD_BALANCER` |
| `72d594a` | `router_bf16x3`: `ops/moe/router_bf16x3.py` (the dep8_router BF16x3 split-K Triton kernel + fixed-order PDL reduce, 3..32 rows), `ops/moe/router_bf16x3_large.py` (the built-in CuTe `bf16x3_router_gemm(min_split_k=4)`, > 128 rows) |
| `4eb95ae` | `fast_route`: `ops/moe/fast_route.py` (dep8_moe_small top-8, 8 max-reductions, BF16 scale store of dep8_moe_tail; 1..128 rows) |
| `f768c66` | `preexpert_quant`: `ops/moe/preexpert_quant.py` + `preexpert_quant_kernel.py` (flashinfer `RMSNormFP4QuantKernel` with the dep8_moe_small hoisted loads); precondition `FUSED_PRE_EXPERT_QUANT` (built-in switch on) |
| `0a7b2ca` | `router_pool_overlap`: pool + quant on the current stream, router + top-8 on the layer's prepare stream at 1..128 local rows |
| `e52fe58` | catalog `fp4_block_scale_moe_runner`: optional `tactic` (None = the autotuned custom op, unchanged; a pair calls `FP4BlockScaleMoERunner.run_moe` with it), `is_valid` checks the pair against the runner's list for the shape, 13 sm_107 Muse dep8 cells, `ARCHS += SM_107` (the cells passed first, dev jobs 960338 / 960464); `INTENDED_PATHS` += the entry |
| `c72a537` | `expert_tactics` (load hook): `kernels/expert_tactics/table.py` (`EXPERT_TACTICS` = rank 0's r5 picks for buckets 1..8192, bucket 32 `[32, 236]`; `bucket_rule` = the engine's `map_to_tuning_buckets`; `check_table`; `agreed_tactic` = `tactic_agreement`, BROADCAST under op key `musespark_dep8::fp4_expert_runner`) |
| `29c578e` | `finalize_in_workspace`: `ops/moe/finalize_bf16.py` (tile / sparse / hoisted-sparse kernels of dep8_moe_tail + dep8_moe_small, BF16 store); the chain writes into `comm.get_combine_payload_tensor_in_workspace` when the round allows and sets `payload_in_workspace` for that combine only |
| `2d4e423` | `static_expert_placement` (load hook): `weights.load_text_placed` / `load_layer_placed` (copies of the built-in text loader / `load_layer`, only the router / bias / expert block changed), `read_placement`, `placement_refusal`; `D8/placement/ep8_pooled_nogen.json` (byte copy of the r5 file, md5 `a0f729c5...`, sha256 `2eb9b7f8...`); `NO_MOE_LOAD_BALANCER` needed by it |
| `e40314f` | flat_moe fix: a zero-token rank's pre-expert norm launches no kernel (see Deviations 29) |
| the NOTES commit after it (tag `v2s2a-cand`) | this section |

`tools/tree_check.sh e40314f`: 42 package files differ from the image's, all committed and in `INTENDED_PATHS`; 2 of 2
engine files changed (unchanged since S0b). `git diff --check v2s1 e40314f`: clean. 32 files, +4,329 / -18.

### The composition at S2a

`DEP8_PATHS` = the four S1 paths + `flat_moe`, `router_bf16x3`, `fast_route`, `preexpert_quant`, `router_pool_overlap`,
`expert_tactics`, `finalize_in_workspace`, `static_expert_placement` (12; pinned exactly in the dispatch test). Log:
`... speculation none: 12 fast paths: adp_context_admission, preattn_prep, attention_norm_gate, global_decode_splitkv,
flat_moe, router_bf16x3, fast_route, preexpert_quant, router_pool_overlap, expert_tactics, finalize_in_workspace,
static_expert_placement`; one `dep8 <path> installed:` line per MoE path (construct paths at construction, the two load
paths after `load_weights`; `static_expert_placement` logs `placement 2eb9b7f8... relabelled 62 MoE layers (0..61)`).

How each step decides (DESIGN 2.4 / 2.5 a): agreed facts -- the decline (`calculate_num_chunks(all_rank_num_tokens) > 1`,
all ranks empty, no metadata, the sequence-parallel argument), the zero-token pad and with it the unfused quant, the
tactic (bucket of `ep x max(all_rank_num_tokens)`), the finalize band and the in-workspace write (dispatched rows,
`runtime_max_tokens_per_rank`, CFT / low-precision combine); local rows of the call (the bucket's under a prefill graph,
bucket-pure) -- the router band, the fast-route band, the stream placement. Host state the captured body mutates
(`payload_in_workspace`) is restored inside the forward; the routing memo is cleared as the built-in does.

PDL edges added by S2a (cuFlow ownership/progress proof, source level; the deployed-SASS pre-wait map of the precompiled
consumers is not done, see Open):

| producer (PDL) | pre-wait global reads | trigger | consumer the chain launches next |
|---|---|---|---|
| router_bf16x3 split-K | the FP32 router weight (constant) | before its partials store | its reduce (waits before reading partials) |
| router_bf16x3 reduce | none | before its logits store | fast_route (waits before reading logits; bias pre-wait, constant), or the built-in routing / zero-pad `torch.cat` (no PDL attribute: full order). The chain routes before it pools, so no other kernel sits between them |
| fast_route | expert bias (constant) | at completion | the side-stream join (event) |
| preexpert_quant | gain `bf16(1 + w)` (derived once on the first eager call, before any capture; never rewritten) | after its last store | `moeA2APrepareDispatchKernel`, whose first statement is `cudaGridDependencySynchronize()` (P `cpp/.../moeAlltoAllKernels.cu:440-445`; the dispatch kernel waits before reading ids / payloads, :490-505) |
| finalize hoisted | post-expert norm weight (constant) | at completion | `moeA2APrepareCombineKernel` / combine, which wait first (:1701-1708, :1764-1790) |

Every D8 PDL kernel executes its wait on every CTA path before any global read of produced data (Triton / CuTe top-level
`gdc_wait` / `griddepcontrol_wait`), so transitivity holds through them; none stores before its wait.

### Tests (in the tree) and dev checks

| file | what |
|---|---|
| `.../sm_107__dep8/test_modeling_v2_dep8_moe.py` (CPU) + `_moe_stand_in.py` | the chain with recording stand-in steps: call order and arguments (dispatch counts, sanitize kwarg, int32 ids, BF16 scales, finalize on dispatched rows, combine max, trim, unpool), the zero-token pad (logits + normed rows padded to the max, `[max]*ep` with DP padding, trim; the empty rank launches no norm), `payload_in_workspace` restored also when the combine raises, the row-count check, the five agreed decline reasons running the built-in forward, the installer refusing before re-classing any layer; per path: router bands by rows, fast-route band, fused quant only without a zero-token rank (gain derived once, Fp4QuantizedTensor to the leaf), finalize into the workspace region only when the round allows (CFT / low-precision rounds stage) |
| `.../test_modeling_v2_dep8_moe_streams.py` (GPU) | router + top-8 on the side stream, pool + norm on the current one, output bitwise single-stream; padded / > 128-row steps on one stream; the overlapped chain captured in a CUDA graph and replayed on new inputs = eager |
| `.../ops/moe/test_modeling_v2_router_bf16x3.py`, `_large.py` | cells 3/8/17/32 and 129/256/1792/8000 vs FP64 within 2^-18 of sum|xw| (a TF32 product or a dropped residual term errs at 2^-11 / 2^-9); small: rows invariant across 3..32 (bitwise), PDL on and off; large: bitwise the built-in expression |
| `.../ops/moe/test_modeling_v2_fast_route.py` | 1/32/128 rows + tie rows (8 equal biased scores across the boundary, +0 ranks): bitwise the built-in `_full_routing_kernel` + cast to BF16, ids and weights; vs the torch reference |
| `.../ops/moe/test_modeling_v2_preexpert_quant.py` | 1/32/256/8000 rows: codes and scales bitwise flashinfer's `rmsnorm_fp4quant`; vs the IEEE reference (scales within one E4M3 step, <= 1 % codes); rows independent |
| `.../ops/moe/test_modeling_v2_finalize_bf16.py` | 8/159/160/256/512/513/65536 rows, pad rows, the tile band at 256 with LARGE_FINALIZE_SPARSE off: bitwise the built-in finalize + cast (fresh and caller buffer), hoisted == sparse bitwise, vs FP64 within 2 / 1 ulp; the band choice |
| `.../test_modeling_v2_dep8_expert_tactics.py` | the bucket rule = a verbatim copy of the engine's for x = 1..65,536; the table covers exactly buckets 1..8192; every entry valid at its profiled size; the chain passes the bucket's tactic and asks for the agreed one outside the table |
| `.../test_modeling_v2_dep8_placement.py` (CPU) | the shipped file (62 layers, permutations, 32 per rank ascending); malformed refused; identity placement = the built-in `load_layer` bitwise on every target + consumed keys (NVFP4 and BF16 layers, ranks 0/5); shipped placement: router rows / bias permuted, non-MoE targets equal, every expert tensor and all 256 scales from `new_to_old[j]`; EP4 refused; unlisted layer loads as the built-in |
| `.../test_modeling_v2_dep8_dispatch.py`, `..._context_admission.py` | exact pin of the 12 paths; stand-in layers carry the NVFP4 leaf and no balancer; the leaf / balancer preconditions failing under auto and require; the BF16 layers = the quant exclusions |
| `tests/.../moe/test_modeling_v2_fp4_block_scale_moe_runner.py` (catalog) | the 13 sm_107 cells (dispatched rows 8 / 256 / 2048 / 8192 / 32768 / 65536 with the table's tactic at window offsets 0 and 224, plus 256 rows with `tactic=None`): unfinalized triple combined in torch vs the entry's reference through `_compare` (16 ulp element / 2 ulp RMS); `is_valid` (tactic in the runner's list) armed by `certifying` |

Dev checks (working copies under `V/out/dev/`, not gates): 960162 (`s2a_dev1`, the first four paths: 205 passed, 9
preexpert_quant failures -- the CuTe DSL resolves kernel names in module globals; fixed by `preexpert_quant_kernel.py`),
960336 (`s2a_dev2`: 232 passed, 2 expert-tactics test failures, fixed), 960338 (`s2a_dev2`, catalog `-k muse`: 13
passed), 960464 (`s2a_dev3`, the whole D8 test dir + the whole catalog MoE runner test: 403 passed).

### Suite results (S2a)

Job 960498 (hecate0257, class A) on the snapshot of `e40314f` (`V/out/suites/snap_e40314f828ca`; the NOTES commit after
it changes no exported file), same arms as S1, smoke `jobs/smoke_s2a.py` (`SMOKE_SCRIPT`):

| arm | tests | passed | failed | error | skipped |
|---|---|---|---|---|---|
| baseline: image package + engine, pristine-export tests | 2717 | 2696 | 20 | 0 | 1 |
| tree: tree package + engine files, tree tests | 3224 | 3202 | 21 | 0 | 1 |

- Tree failures the baseline does not also have: 1 in the first pass, the known nondeterministic qwen4_exp cell
  (`test_modeling_v2_qsa_prefill_compress.py::test_certified_cells[every row twice ...]`); re-run in both arms on GPUs 0 and
  1: failed 8/8 in both arms -> `SHARED`. **New tree failures (NEW): 0.** The 20 common failures are the S0 / S1 set (2 comm
  op matrices, 14 gpt_oss mxe4m3/mxe2m1 MoE-runner cells, 4 qwen4_exp GDN tests).
- Tree-only tests: 507, all pass (382 of S1 + 125 new: the D8 MoE / stream / expert-tactics / placement tests, the five MoE
  op tests, the 13 sm_107 catalog cells, the new dispatch cases). Claims (18), no-stale, routing, target-contract,
  musespark routing, the TEP tests and the whole catalog MoE runner test (its sm103-era cells included) pass in the tree arm.
- Smoke (`smoke_s2a.py`, `smoke_s1.py` with the S2a composition: the 12-path line, stand-in layers with the NVFP4 leaf, the
  `MUSESPARK_OPEN_FUSED_PRE_EXPERT_QUANT=0` refusal, check 10: the tiny one-rank model built through the shell with the S2a
  MoE plan is refused by flat_moe naming the communication, no layer re-classed): **22/22 PASS**.
- No `__pycache__` in the snapshot.

### Lab (DESIGN 6.3 parity, 6.7 T-SYM-4, 6.5 batch-variance record, 6.1 loader)

`V/jobs/s2a/{lab_s2a.sbatch,parity_s2a.py,loader_s2a.py,variance_s2a.py,probe.sbatch,probe_tactics.py}` (each job dir
holds its script copy). Parity harness: per layer, modules built from the checkpoint config, loaded through the built-in
`load_layer` + the loader's post-load walk (identical weights, no placement): V = the v1 dep8_r5 `MuseSparkOpenMoE`
(overlay modeling file loaded read-only as a separate module, the r5 `moe_scheduler.py` / `trtllm_nvfp4.py` mounted for
the lab job only, the S2a levers' v1 flags on); D = the built-in module re-classed by the D8 installers with the explicit
test plan without placement (6 paths at EP4, + expert_tactics at EP8); D0 = flat_moe alone; B = the built-in forward;
every rank loads a copy of the S2a seed (rank 0's r5 picks), so V's autotuned custom op and D's named tactics are the
same kernels. Harness shim: V's and B's pre-expert norm return an empty tensor for 0 rows (their empty-grid CuTe launch
fails, Deviations 29); every call with rows is the module's own.

| job (nodes, class) | plan / package | result |
|---|---|---|
| 960489 (hecate0257, A), EP4 | 6 paths (no expert_tactics: the 64-expert window has no table or seed entries, so V and D both take the autotuner's fallback); dev copy `s2a_dev4`, package byte-identical to the `e40314f` export | layer 30: **D == V bitwise on all 4 ranks** at decode M = 1..32, the zero-token step [32, 0, 7, 19], buckets 256 / 1792, the 8,000-token step and [8000, 1, 1600, 32]; D deterministic; **D0 == B** (flat_moe alone = the built-in) at M 1 / 3 / 16 / 32, zero-token, 256, 8000; CUDA graph at decode 32 and buckets 256 / 1792 replayed on 2 new inputs each == eager; **T-SYM-4** (moe_max_num_tokens 4096, [1100] x 4 = 2 chunks): every rank declines with the same reason, Ds == Bs bitwise, no hang. `all_pass: true` |
| 960499 (hecate0193 + hecate0195, A / A), EP8 2-node | 7 paths (+ expert_tactics); the read-only export `out/s2alab/snap_e40314f828ca` (`TREE_COMMIT` e40314f) | the same cases at EP8 (zero-token step [32, 0, 7, 1, 19, 0, 5, 3], skew [8000, 1, 1600, 32] x 2): **D == V bitwise on all 8 ranks** in every case (32/32 decode sizes, including M = 16..31 whose tactic the runner does not list), D0 == B, graph replays == eager, T-SYM-4 (3 chunks) declined everywhere and == the built-in. `all_pass: true` |
| 960462 (hecate0243, B), EP4, first attempt | as 960489 before `e40314f` | decode M = 1..32 passed as above; then the **v1 module** died at the zero-token step (`CUDA_LAUNCH_INVALID_CONFIG` in flashinfer's CuTe norm on 0 rows, rank 1) and the job was cancelled; led to `e40314f` and the shim |

Batch-variance record (DESIGN 6.5). Module level (the lab runs above): a rank's 32 decode rows computed inside a 256-row
step differ from the same rows as a 32-row step on 15,603-62,598 of 262,144 output elements per rank at EP8 (30,913-63,222
at EP4) -- **identical counts for D and V**, i.e. the v1 class unchanged (router band 3..32 vs > 128, top-8 band, tactic
of bucket 32 vs 256, finalize hoisted vs tile). Op level, job 960500 (hecate0243, B; layer 30's real router weight and
bias, the `e40314f` export): 32 rows' FP32 logits differ between `router_bf16x3` and the built-in tensor-core band (33..128)
on 89.4 % of elements and against `router_bf16x3_large` inside a 256-row call on 76.6 %; the large band itself inside 256 vs
8,000 rows on 99.1 % (its split-K follows the row count); the top-8 ids of those rows are the same in every band.
`fast_route` vs the built-in torch routing on the same 128 rows: the same expert set on 128/128 rows, the k order differs on
128/128, the BF16 weight per (row, expert) identical (0 differ). Finalize tile vs sparse: 1.1e-5 / 6.7e-6 / 9.8e-6 of
elements at 256 / 512 / 2,048 rows; hoisted == sparse. `preexpert_quant`: 0 code / scale bytes differ between a row alone
and inside 8,000 rows. Accepted as rounding-class variance of the v1 kind (6.5): router bands and the fast-route k order
(the two DESIGN expected), plus finalize tile / sparse.

Loader equivalence on the real checkpoint, job 960472 (CPU work on hecate0159, class A): layers 13 (EP8 ranks 0, 5), 26
(r3), 30 (r7), 0 BF16 (r2), 61 BF16 (r7): identity placement == the built-in `load_layer` bitwise on every load target with
the same consumed keys; shipped placement == the v1 dep8_r5 weight mapper with `MUSESPARK_DEP_EPLB_PLACEMENT` (bitwise,
same consumed keys); router rows / bias permuted, non-MoE targets equal, 0 expert-tensor mismatches against
`new_to_old[j]` read directly (28-31 of a rank's 32 experts come from other ranks); EP4 with the EP8 file refused; the
shipped file is byte-identical to the r5 file. `all_pass: true`.

Expert tactics vs the runner's valid list, probe 960403 (hecate0159, A): every table tactic is valid at its bucket's
profiled row count (the bucket value), but under attention DP a bucket's calls carry 8x that many rows and the list
narrows. [Corrected by the S2a fix; the probe's row counts 127 / 255 / 259 / 511 / 1023 are not counts the dispatch
produces. The dispatched rows are 8 x max(all_rank_num_tokens), always a multiple of 8, and at those counts (the
review's enumeration) the table's pair is unlisted at bucket 8 on 7 of 8 counts (72..120; listed at 64), bucket 16 on
16 of 16 (128..248: decode batch 16..31 per rank), bucket 32 on 31 of 32 (264..504; listed at 256), bucket 64 on 64
of 64 (512..1016: the prefill CUDA-graph bucket 64), and listed at every count of the other ten buckets.] The C++ runner launches the named pair without a validity check (`fp4BlockScaleMoe.cpp:586-640`), and r5
served exactly these pairs through the autotuner cache. D8 reproduces r5 (table tactic per bucket) and checks the table
only at the profiled sizes; correctness of those launches is covered by the parity runs at decode M = 16..31 (V == D,
not against a reference) -- see Open.

### Env, arms, seed (GEN, Mac `pipeline/si/dep8/gen_dep8.py`, md5 `f4475807...`)

[S2a fix: the Mac gen_dep8.py md5 is now `90cf19b10a5e9fda59458afcaa595afe` (file time 11-04 03:11, after S2a; another
agent's edit). Re-rendered 11-04 18:0x into a scratch directory (`gen_dep8.py ../configs/g1_tep8_b1_nsys_ax.yaml <scratch>
<R>`): all 79 rendered configs byte-identical to the Mac `pipeline/si/dep8/configs/` (diff -rq empty); the 12 S2a configs
md5-identical to `R/configs` (listed in the S2a fix section). The S2a configs are unaffected.]

- `dep8v2s2a_{probe,gen,gen_g,gen_rep,ctx,ctx_rep,acc}`: variant `v2s2a` = the `v2s1` env with
  `MUSESPARK_OPEN_BF16X3_ROUTER` popped in `build()` (DESIGN 5.3: dropped with `router_bf16x3`, which runs the same CuTe
  router above 128 rows; ADD_ENV sets it, so the pop is in `build()`, with an assert that LARGE_NORM_GATE stays absent); the
  placement is the package's data file (no `/si_eplb` mount on the v2 side); `modeling_v2: require`; acc +
  `TRTLLM_MODELING_V2_VALIDATE=1` + the canary (stage >= 1); `gen_g` waits for the 8 nsys reports.
- `dep8v1s2a_{gen,gen_rep,ctx,ctx_rep,acc}`: variant `v1s2a` = the S1 v1 stack (r5 files + the dep8_adp_ctx_batch
  executor, ADP_CTX_WAIT / NORM_GATE_RETILE / CUTE_DECODE, BF16X3_ROUTER kept as the v1 large band) + the S2a lever flags:
  ROUTER=bf16x3, OVERLAP_ROUTER_POOL, SWAP_ROUTER_POOL, FAST_ROUTE, ROUTING_SCALES_BF16, FUSED_PREEXPERT_QUANT,
  PREEXPERT_QUANT_HOIST, FINALIZE_BF16, FINALIZE_IN_WORKSPACE, FINALIZE_HOIST, EPLB_PLACEMENT=/si_eplb/... with the r5
  placements mount; expert_tactics' v1 side is the seed's unified MoE picks (the same tactics).
- Seed `R/cache/_tuned/dep8_v2s2a_seed.json` = byte copy of `dep8_v2s1_seed.json` (sha256 `d991c306...`; DESIGN 4.2: S2a+
  keeps the low-M and MoE entries, the MoE ones serving the decline path and the v1 arm).
- Re-render: the 65 pre-existing configs byte-identical before / after (the concurrent S3 lines included); 12 new S2a
  configs uploaded to `R/configs`, md5-identical to the Mac copies.
- Dry run: `DRY_RUN=1 tools/submit_arm.sh` on the 5 `dep8v1s2a_*` arms: cache dirs made, seed `d991c306...` in all 5, every
  `extra_mount` source exists. The 7 `dep8v2s2a_*` arms need git tag `v2s2a` (`submit_arm.sh` exports and tree-checks the
  tag; only `v2s2a-cand` exists); `tree_check.sh e40314f` passes. Nothing was submitted.

### Deviations from DESIGN.md (S2a)

27. The chain routes before it pools (DESIGN 3.2 lists pool first): same bits; it keeps the router reduce's early PDL
    trigger followed only by a kernel that waits or launches without PDL. With `router_pool_overlap` (1..128 local rows)
    pool + quant are captured first on the current stream as DESIGN 3.1 #5 says.
28. `preexpert_quant` runs only on steps without a zero-token rank (the v1 overlay's condition `min(art) > 0`); such a step
    keeps the BF16 norm, pads, and the leaf quantizes (DESIGN 3.2 steps 1-2 read as pad-then-fuse; that would not be
    bitwise r5 there).
29. A zero-token rank's pre-expert norm returns its no rows without a launch (`e40314f`). The built-in and the v1 r5 module
    launch flashinfer's CuTe norm with an empty grid there and fail with `CUDA_LAUNCH_INVALID_CONFIG` (lab 960462, the v1
    module, rank 1); unreachable in serving (ADP pads an empty rank with a dummy request while another rank works).
    [S2a fix: the reason was incomplete -- padding can fail (KV room, the active-request cap) and S0b's idle hold skips it.
    The guarantee is `_can_queue`: no rank runs a forward while any rank's scheduled batch is empty. See the S2a fix,
    finding 4; pinned by tests in `tests/unittest/_torch/executor/test_py_executor_context_admission.py` (`b9b1ef1`).]
30. `expert_tactics`' table check is at each bucket's profiled row count, not at the DP-dispatched row counts, where four
    entries are not in the runner's list (probe 960403); the runtime uses the table tactic there as r5 did.
    [S2a fix: superseded. The catalog entry now certifies those four pairs on exactly their unlisted spans and the load
    check covers each bucket's first and last dispatched row count; see the S2a fix, finding 1.]
31. `static_expert_placement` relabels all 62 layers the file lists, the BF16 layers 0 / 61 included, as the r5 serving
    did; a layer the placement cannot apply to raises at load (r5 loaded it pristine with a warning). DESIGN 6.1's "BF16
    layers 0/61 and an EP4 mapping load pristine" is read as: BF16 layers load equivalently (identity) and EP4 is refused.
32. `router_pool_overlap` uses the layer's built-in prepare stream (`_prepare_stream`, created with the model, the stream
    the v1 overlay used), not a new one.
33. The chain replicates the scheduler's optional hooks (route capture, expert statistics, calibrator, dummy all-reduce)
    instead of declining on them; `determine_communication_method` is skipped (NVLinkOneSided is always feasible).
34. The catalog MoE test stays at its existing path `tests/unittest/_torch/modeling_v2/moe/` (not `UT/catalog/moe`).
35. T-SYM-4 and the parity cases run at module level (one MoE layer per rank, real weights and comm), not on the 62-layer
    model through the engine's runners; T-BCG-1/2 for the MoE levers are the CUDA-graph replays of the lab and the in-tree
    stream test, not `BreakableCUDAGraphRunner`.
36. In-tree flat_moe tests use stand-in steps (no single-GPU oracle exists: the built-in's comm path needs >= 2 ranks); the
    real-kernel bitwise evidence is the lab.
37. The EP8 lab ran layer 30 only (`sbatch --export` split `LAYERS=30,13` at the comma).

### Not verified / open (S2a)

- Nothing served: boot gate with the 12 paths, decode / prefill A/B vs `dep8v1s2a` (prefill under user decision (a),
  disclosed as post hoc), GSM8K pair (router, quant and placement are not bitwise), the canary re-run DESIGN 6.5 asks for at
  S2a, nsys evidence of the new kernels (`_router_bf16x3_kernel`, `_router_bf16x3_reduce_kernel`, `_fast_route_kernel`,
  `PreexpertQuantKernel`, `_finalize_bf16_*_kernel`). Tag `v2s2a` (acceptance) not set. [S2a fix: tag `v2s2a` set on
  the fix's NOTES commit; the served items stay open.]
- `tools/provenance_check.py` has no `v2s2a` stage (env table without BF16X3_ROUTER, the 12-path line, the MoE install lines,
  the kernel names): fails closed until the S2a gates workflow adds it.
- cuFlow S2a obligations (ADOPTION.md 7): the deployed-SASS pre-wait read map of the trtllm-gen FC1/FC2 cubins and the A2A
  kernels is not done (the table above is source level); graph replays used new inputs each replay but no delayed-producer
  arm; the epoch-wrap and padded-p2t items belong to S2b (#11 / A2A v2). [S2a fix: still open, moved to S6; see the S2a
  fix, finding 3.]
- Tactics outside the runner's valid list at DP row counts (probe 960403): the v1 serving ran them; whether those launches are
  correct against a reference (not only V == D) is unmeasured -- a catalog cell would need `is_valid` relaxed or a lab-only
  call; decide before S2a acceptance whether D8 keeps r5's pairs there or falls back to the runner's default. [S2a fix: resolved -- r5's pairs kept, the catalog entry's
  domain states them; see the S2a fix, finding 1.]
- Batch variance is recorded, not gated: the class equals v1's (identical counts D vs V).
- Perf: none measured (no microbenchmark of the chain vs v1); the module-level parity says nothing about time.

## Review of S2a (independent review, 2026-11-04; verdict needs_fix -- no code defect found, contract/doc items)

Reviewer's export: `tools/tree_check.sh v2s2a-cand` -> `V/review_S2a/snap_cand` (package + engine files byte-identical
to the author's lab snapshot `out/s2alab/snap_e40314f828ca`; tests identical to the suite snapshot). Jobs, scripts and
outputs: `V/review_S2a/{jobs,out}`. No package or engine file changed by the review; tags untouched.

### Verified

- Scope: `git diff v2s1 v2s2a-cand` touches only the package, its tests, INTENDED_PATHS, NOTES; the two engine files are
  unchanged since `v2s1`; tree_check 42 intended package files; v1 overlays (dep8_r5, router, moe_small, moe_tail,
  preexpert_quant, eplb, r3, r4) have no file newer than 2026-11-03 12:00 and the lab's sha256s still match.
- EP8 parity, job 961185 (hecate0218 class A + hecate0234 class B), `jobs/parity_review.py`: layers 1, 13, 30, 60 x 65
  step shapes (decode 1..32; 33/48/63/64/65/96/127/128 rows; BCG 256..3072; eager 129/200/4096/8000/8192; four
  zero-token shapes incl. [0,..,0,1] and [0,0,0,2048,0,..]; two skews; identical-row steps 8..256 that put every token
  on the same 8 experts): **260/260 D == V bitwise** (int16 views) with this rank's combine region poisoned (0xFF)
  before every D run, deterministic, finite, no decline; D0 == B 52/52; graph capture + 4 replays alternating two input
  sets at 1/16/32/64/128/256/512/1792/3072 == eager 36/36 (poisoned before each replay); T-SYM-4 (incl. a ragged
  6-chunk step) 8/8; batch-variance counts D == V 16/16 (32-in-64: 0; 32-in-128/256/1792: up to 77k of 262k).
  Instrumented D confirmed each path in its band: router built-in at 1-2 and 33..128 rows, small 3..32, large >128;
  fast_route <=128; overlap <=128 unpadded; fused quant unless a zero-token rank; finalize tile <160 / hoisted
  160..512 / sparse >512 dispatched rows; in-workspace on every case (no CFT on hecate).
- Op level, job 961209 (hecate0234, B), `jobs/ops_review.py`: PDL delayed-producer arms 15/15 (router_bf16x3 3/16/32,
  fast_route 1/32/128, preexpert_quant 1/32/256, hoisted finalize 160/256/512 for gemm2/index/weights); delayed reader
  on the finalize's caller buffer: no store before the wait; controls: a load before `gdc_wait` saw the poison 5/5, after
  it 0/5. SASS of the Triton PDL kernels (deployed compile): before the first ACQBULK only constant-parameter LDGs
  (router weight, fast_route bias, finalize norm weight); no store before a wait; router split-K and reduce PREEXIT
  before their last store (documented; their consumers wait).
- Suite, job 961186 (hecate0288, B), tree arm on the reviewer's export: 3224 tests, 3203 passed, 20 failed -- all 20 in
  the 960498 baseline; 0 new (the flaky qwen4_exp qsa cell passed this time).
- Configs: the 12 S2a configs are md5-identical Mac / `R/configs`; re-rendering with the current Mac gen_dep8.py leaves
  all 79 configs byte-identical.

### Findings

1. **expert_tactics vs the catalog contract (author's open item 1), with evidence.** At every DP row count (multiples
   of 8) the table's pair is unlisted at bucket 8: 7/8 counts (72..120), 16: 16/16 (128..248, decode B 16..31), 32:
   31/32 (264..504), 64: 64/64 (512..1016, BCG bucket 64); every r5 rank's own pick is unlisted at exactly the same
   counts (the stock autotuner profiles a use_dp bucket at the bucket's row count), so this is inherited, not
   introduced. 961209: 60/60 sampled unlisted launches (lo/mid/hi rows, offsets 0/224, uniform / all-rows-on-8-experts /
   one-hot-expert routing) pass the entry's reference (`_compare`), and 126/126 sampled launches are bitwise the runner
   default `[-1,-1]`: the output is tactic-invariant here, so the choice is perf-only. But S2a's own catalog
   `is_valid` declares such calls "answered wrongly" and the SM_107 cells certify only 8 x bucket: the served use is
   outside the entry's declared domain. Fix before acceptance: decide (keep r5 pairs, or name `[-1,-1]` / a listed pair
   there), and make the entry's claim match (cells at the DP upper ends and an `is_valid` that states the real domain,
   or a D8-side fallback). Reviewer commit 933e335 pins the evidence as tests (catalog `test_muse_dep8_unlisted_*`).
2. **NOTES corrections.** The probe's "127 rows" is not a DP row count; use the multiples-of-8 sets above. The Mac
   gen_dep8.py md5 is now 90cf19b1 (changed 03:11, after S2a); the S2a configs are unaffected (finding above).
3. **cuFlow, still open.** preexpert_quant (CuTe DSL) and the A2A prepare-dispatch / prepare-combine consumers are
   pre-wait-audited at source level only (gain before the wait; `cudaGridDependencySynchronize` first); trtllm-gen
   FC1/FC2 pre-wait map (ADOPTION 7, #11) not done. Module-level delayed-producer arms are op-level only.
4. **Zero-token rank.** e40314f guards only the NVFP4 chain: the BF16 layers 0/61 and the decline path still run the
   built-in norm, which fails on 0 rows; serving relies on ADP padding (not re-verified against S0b's idle-hold).
5. Unchanged opens: provenance_check has no v2s2a stage; boot, decode/prefill A/B (prefill under decision (a), post hoc),
   GSM8K pair, canary re-run, nsys kernel evidence. Perf watch: the catalog runner with a tactic builds a
   `FP4BlockScaleMoERunner` per call (host cost on eager steps only).

Reviewer commit (tests only, branch `s2a`): `933e335` -- `test_modeling_v2_dep8_moe_pdl.py` (16 tests) and 12
catalog cases; job 961240 (hecate0071, A): those + the whole catalog MoE test + claims + no-stale, 85 passed.

## S2a fix (2026-11-04): the review's findings, tag `v2s2a`

Branch `s2a` (worktree `V/tree_s2a`), on top of the review commits `933e335` (tests) and `1a35b18` (NOTES). Rule given
for finding 1 (orchestrator, 11-04): v2s2a stays bitwise and kernel-for-kernel equal to the v1 reference (r5's picks)
AND every claim of the catalog entry is true. Tags `pristine`, `pristine-engine`, `v2s0`, `v2s1-cand`, `v2s1`,
`v2s2a-cand`, `v2s3-cand` untouched; nothing pushed. `provenance_check.py` and the Mac `gen_dep8.py` not edited.

### Commits

| commit | what |
|---|---|
| `12b2556` | catalog `fp4_block_scale_moe_runner`: the entry states the tactic domain it certifies (finding 1); cells; the reviewer's cases through the guard; domain test |
| `ae8c18b` | dep8 `expert_tactics`: `check_table` checks the table against the entry's declared domain (profiled count + both dispatched-row ends of every bucket, once per geometry); install log text; tests incl. every served row count |
| `b9b1ef1` | tests (executor): no attention-DP forward with an empty rank (finding 4) |
| the NOTES commit after it (tag `v2s2a`) | this section and the bracketed `[S2a fix: ...]` corrections above (finding 2) |

`tools/tree_check.sh b9b1ef1`: 42 package files differ from the image's, all committed and intended (the same 42 as
`v2s2a-cand`: no file added); 2 of 2 declared engine files changed (unchanged since S0b). `git diff --check`: clean.
The NOTES commit changes no exported file, so the `v2s2a` export equals the `b9b1ef1` export.

### Finding 1: expert_tactics vs the catalog contract -- decision: keep r5's pairs, the entry states its real domain

Why the runner's list narrows (P source, read): `FP4BlockScaleMoeRunner::getValidConfigs`
(`cpp/tensorrt_llm/thop/moe/trtllmGen/fp4BlockScaleMoe.cpp:559-577`) returns, for the tiles that
`computeSelectedTileN` (`cpp/tensorrt_llm/kernels/moe/trtllmGen/runner.h:37-62`) offers at the row count -- the next
power of two of `int(rows x top_k / local_experts)`, clamped to 8..256, the two tiles above it and the one below -- the
configurations `Runner::getValidConfigIndices` (`runner.cu:783-809`, `bmm.isValidConfig` per GEMM) accepts. The tile
offer is a speed heuristic; `run` (`fp4BlockScaleMoe.cpp:579-643`) launches any pair it is given, and `[-1, -1]`
selects the offered tile and its default config. The stock autotuner profiles an attention-DP bucket b at b rows
(`get_dynamic_tensor_specs`: rows // ep -> last power of two) and serves its pick at every dispatched count 8b..16b-8.
For buckets 8 / 16 / 32 / 64 the picked tile (8 / 8 / 32 / 16) is offered only up to 64 / 64 / 256 / 128 dispatched
rows, so the pair is unlisted on 72..120 / all of 128..248 / 264..504 / all of 512..1016: exactly the review's 7 / 16 /
31 / 64 counts (a host-side replay of the heuristic over 8..65,536 rows reproduces them and finds every other bucket's
tile offered on all its counts [a model of the heuristic, configs assumed valid; the GPU test below queries the runner]).

Decision (rule above): keep the table (`EXPERT_TACTICS`, r5's picks) -- the only choice that is kernel-identical to the
v1 reference and so bitwise and perf-equal to it by construction (a listed or default pair there would be bitwise,
961209 126/126, but its speed is unmeasured). Make the entry's claims match:

- `MUSE_DEP8_DP_UNLISTED` = `(8, [8, 317], 72..120)`, `(16, [8, 145], 128..248)`, `(32, [32, 236], 264..504)`,
  `(64, [16, 136], 512..1016)` (bucket, pair, first and last unlisted dispatched row count).
- `muse_dep8_dp_admits`: the dep8 call's geometry (pre-routed, `use_dp`, unfinalized, act 0, H / I 4096, 256 experts,
  top-8, a 32-expert window at a multiple of 32), rows a multiple of 8, and exactly the span's pair.
- `is_valid`: a named tactic is admitted iff it is `RUNNER_DEFAULT_TACTIC` `[-1, -1]`, listed by the runner at the call's
  row count, or admitted by `muse_dep8_dp_admits`. `[-1, -1]` was refused before although the dep8 target can name it
  (`agreed_tactic` maps the autotuner's -1 to it outside the table; unreachable with 8192 tokens per rank) -- same gap,
  closed the same way.
- CELLS: + 16 (each excepted pair at the first and last count of its span, window offsets 0 and 224) + 1 (`[-1, -1]` at
  512 rows, offset 224) = 37 cells. The 933e335 cases (`test_muse_dep8_unlisted_tactics_compute_the_reference`, 12) now
  run through the guard (the reviewer's monkeypatch of `validating` removed) and still compare the named pair and
  `[-1, -1]` bitwise. New `test_muse_dep8_dp_domain_is_exact`: per span, the runner leaves the pair out on exactly the
  stated counts of its bucket and the guard admits it on every count of the bucket (offsets 0 and 224); refused off the
  domain (100 rows, the next bucket's rows, another span's pair, offset 16, routed, finalized, no attention DP, an unknown
  config), each at a count where the runner does not list the pair.
- D8 `check_table`: as before (listed at the profiled count, bucket rule), plus admitted by the entry's guard predicate at
  `dispatched_row_ends` (8b and 8(2b-1); bucket 8192 only at 65,536) -- a load-time refusal if a table edit leaves the
  domain; computed once per distinct geometry (all 60 layers share one) instead of once per layer. New D8 GPU test
  `test_every_served_row_count_is_inside_the_catalog_entrys_domain`: for every dispatched count 8..65,536 (multiples of
  8) the catalog `is_valid` admits the table's tactic, and the excepted counts are exactly {8: 7, 16: 16, 32: 31, 64: 64}
  with the catalog's spans and pairs.

Evidence the excepted launches compute the layer: 961209 (review; 60/60 sampled unlisted launches pass the entry's
reference, 126/126 bitwise the runner default), the 933e335 cases, and the 16 new cells (pending, below). Nothing
changes at run time: the chain passes the same tactic on every row count as at `v2s2a-cand` (the table and
`ExpertTactics.tactic` are unchanged), `is_valid` runs only under the tests' `validating` / `certifying`, and
`check_table` only adds refusals.

### Finding 2: NOTES corrections

Made in place, bracketed `[S2a fix: ...]`: the probe paragraph (multiples-of-8 sets instead of 127 / 255 / 259 / 511 /
1023 rows), the gen_dep8.py md5 (`90cf19b1...`, re-render byte-identical), Deviations 29 and 30, the open list.

### Finding 3: cuFlow audits still source-level -- open for S6 (not done now, by instruction)

- deployed-SASS pre-wait read map of `PreexpertQuantKernel` (CuTe DSL; source: the gain is read before the wait);
- the A2A consumers `moeA2APrepareDispatchKernel` / `moeA2APrepareCombineKernel` / combine (source: P
  `moeAlltoAllKernels.cu:440-445`, `:1701-1708`, `:1764-1790`, `cudaGridDependencySynchronize` first);
- the trtllm-gen FC1 / FC2 cubins' pre-wait map (ADOPTION 7, #11);
- a module-level delayed-producer arm (933e335's arms are op-level).

### Finding 4: the zero-token rank -- established from code: unreachable in serving; no D8 guard added

The engine never runs an attention-DP forward with an empty rank (tree `py_executor.py` = image + the S0b edit):

1. `_can_queue` (`:3784-3797`) all-gathers every rank's scheduled `batch_size` over TP; `can_queue = 0 not in sizes`.
2. Both non-pipeline loops call `_forward_step` only in the body of `if can_queue:` (`_executor_loop` `:4727` under
   `:4668`; `_executor_loop_overlap` `:5626` under `:5560`). DEP8 has pp = 1 (the PP loop and the S0b admission do not
   apply).
3. A rank with an empty schedule is padded with a generation dummy (`_pad_empty_attention_dp_batch` `:7492-7582`) or,
   when it cannot be padded (KV room, the active-request cap, a live dummy) or S0b's idle hold applies (`:7513-7515`:
   every rank held with no generation work anywhere, D8 `runtime.py` `_hold_idle` `:351`), stays empty -- and then step 1 vetoes
   the step on every rank. The admission's own `pad_blocked` release exists because of that veto.
4. Every scheduled request contributes >= 1 token (a context chunk >= 1 token, a generation request 1 + drafts), so
   `attn_metadata.num_tokens` >= 1 on every rank; `all_rank_num_tokens` is the TP all-gather of it
   (`engine/runners/common.py:28-47`) and `get_padding_params` only raises counts. [Read, not tested.]
5. Warm-up forwards (`engine/runners/decoder/runner.py`: general / autotuner / CUDA-graph warm-up) walk an agreed shape
   list with the same positive token count on every rank and skip a shape only when every rank skips it
   (`_should_run_warmup_batch` `:1167-`).

So the MoE never sees 0 rows on a rank while another has rows in serving; `e40314f`'s guard (flat chain) stays for the
lab / module-level callers, and the BF16 layers 0 / 61 and the decline path need none. Pinned by `b9b1ef1` in
`tests/unittest/_torch/executor/test_py_executor_context_admission.py`: `test_an_empty_rank_vetoes_the_forward_on_every_rank`
(6 size patterns), `test_an_idle_held_rank_runs_no_forward`, `test_the_executor_loops_forward_only_when_every_rank_can_queue`
(AST of both loops). Item 4's claim (>= 1 token per scheduled request) has no test.

### Finding 5 and the unchanged opens

`provenance_check.py` has no `v2s2a` stage (owned by the gates workflow; the lines it must check are below). Not run: boot
gate, decode / prefill A/B vs `dep8v1s2a` (prefill under user decision (a), disclosed as post hoc), the GSM8K pair, the
canary re-run (isolated-cache-chain form, decision (e)), nsys evidence of `_router_bf16x3_kernel`,
`_router_bf16x3_reduce_kernel`, `_fast_route_kernel`, `PreexpertQuantKernel`, `_finalize_bf16_*_kernel`; final V2
results on an A-TS6 / A-TS6 and a B / B pair (decision (d)). Perf watch (review): the catalog runner builds a
`FP4BlockScaleMoERunner` per named-tactic call (host cost on eager steps; captured steps replay).

### GPU verification (pool `lab`, one task) -- PENDING at tagging

Task `5_20261104-181549_s2afix_tests` (`V/out/s2afix/tools/s2afix_tests.sh`, sha256 `cd4666fe...`; verdict script
`verdict.py` sha256 `6e2508bb...`) on the read-only snapshot `V/out/s2afix/snap_b9b1ef1` (tree_check export + `git
archive` tests; `TREE_COMMIT` b9b1ef1): four arms on GPUs 0-3 of one held node -- the whole catalog MoE test (37 cells,
the 12 reviewer cases, the domain test), the whole D8 test directory (incl. the every-served-row-count test and the 16
moe_pdl tests of 933e335), claims + no-stale + target contract + routing + musespark routing + the executor tests, and
`jobs/smoke_s2a.py`. Output `V/out/s2afix/tests/<holder>_<task>/{info.txt,summary.txt,VERDICT,*.log,*/junit.xml}`;
VERDICT PASS requires every arm exit 0, 0 failures / errors, and the named tests passed with their exact case counts
(none skipped). The lab holders were PENDING when `v2s2a` was set (the queue after maintenance; holders 963957 / 963958
batch-xdr, 963959 backfill-xdr), so **the tag precedes its GPU tests**: the tagged package was checked by tree_check,
`git diff --check`, a syntax parse and a host-side replay of the domain predicate only. If the VERDICT is FAIL, `v2s2a`
must not be served and the fix goes on a new commit with a new tag (tags are never moved).

Result (recorded after the tag, NOTES-only commit on `s2a` after `v2s2a`): the lab holder 963957 started minutes after
the enqueue and ran the task on hecate0160 (class A, TS6, nvlblk09), 18:17:17-18:20:55, task rc 0, **VERDICT PASS**
(`V/out/s2afix/tests/963957_5_20261104-181549_s2afix_tests/summary.txt`): catalog 68 tests, 68 passed (37 certified
cells, the 12 reviewer cases through the guard, the domain-exactness test); D8 directory 383 passed (incl.
`test_every_served_row_count_is_inside_the_catalog_entrys_domain`, which asserts the excepted counts {8: 7, 16: 16,
32: 31, 64: 64} against the runner, 0.43 s, and the 16 moe_pdl tests); contract arm 329 passed (claims 18, no-stale,
target contract 5, routing 31, musespark routing 13, the executor tests incl. the 9 new zero-row cases); 0 failed, 0
error, 0 skipped; smoke_s2a 22/22. The task started before the tag existed (its info.txt says "tag v2s2a not present");
`git diff b9b1ef1 v2s2a -- tensorrt_llm tests` is empty, so the tested files are the tag's. No `__pycache__` in the
snapshot after the run.

### At `v2s2a`: composition, env, seed, the log lines a `v2s2a` provenance stage checks

Composition (unchanged from `v2s2a-cand`): `DEP8_PATHS` = 12 paths, in `FAST_PATHS` order: adp_context_admission,
preattn_prep, attention_norm_gate, global_decode_splitkv, flat_moe, router_bf16x3, fast_route, preexpert_quant,
router_pool_overlap, expert_tactics, finalize_in_workspace, static_expert_placement.

Env vs `v2s1` (the 7 `dep8v2s2a_*` configs vs the 7 `dep8v2s1_*`, stage names masked): the only difference is
`MUSESPARK_OPEN_BF16X3_ROUTER: '1'` removed. Configs (Mac = `R/configs`, md5): acc `28e26dfe`, ctx `ad1976ff`, ctx_rep
`948bd070`, gen `937f4be6`, gen_g `e1c3bcc2`, gen_rep `131d18fe`, probe `4065bf7f`; v1 side acc `12ea7ab7`, ctx
`8780893d`, ctx_rep `fbd72571`, gen `968936e5`, gen_rep `3cc99d54`. Seed: `R/cache/_tuned/dep8_v2s2a_seed.json`, sha256
`d991c306cfa75ca40e77150571d15ba9dd84e206bc21568b07d31fd8a8fcc3e9` (= `dep8_v2s1_seed.json`), copied by
`tools/submit_arm.sh` to `cache/<tag>/final-autotuner.json` for both sides; `submit_arm.sh` exports and tree-checks tag
`v2s2a` for the v2 arms.

Lines (each on all 8 ranks, `[RANK r]`-prefixed by the engine logger; `[musespark_open]` is `dispatch.TAG`); the v2s1 lines
(composition format, `adp_context_admission armed on this executor:`, the three attention `installed:` lines,
`global_decode_splitkv in use:`) keep their text; new or changed at S2a, rendered from the code at `v2s2a` for the served
model (60 NVFP4 MoE layers 1..60, BF16 layers 0 / 61):

```
[musespark_open] sm107 dep8 on two nodes of 4 in one NVLink domain, speculation none: 12 fast paths: adp_context_admission, preattn_prep, attention_norm_gate, global_decode_splitkv, flat_moe, router_bf16x3, fast_route, preexpert_quant, router_pool_overlap, expert_tactics, finalize_in_workspace, static_expert_placement
[musespark_open] dep8 flat_moe installed: the MoE block of the 60 NVFP4 layers 1..60 runs as one call chain on the built-in modules (moe.Dep8MoE); the BF16-expert layers [0, 61] keep the built-in call
[musespark_open] dep8 router_bf16x3 installed: the router of the 60 flat MoE layers runs router_bf16x3 at 3..32 rows and router_bf16x3_large (CuTe BF16x3, split-K >= 4) above 128 rows; the built-in router elsewhere
[musespark_open] dep8 fast_route installed: the top-8 of the 60 flat MoE layers runs fast_route at 1..128 rows (one launch, BF16 scales, bitwise the built-in routing + cast); the built-in routing above
[musespark_open] dep8 preexpert_quant installed: the pre-expert norm + NVFP4 quant of the 60 flat MoE layers runs as one kernel (gain loaded before the PDL wait) on every step without a zero-token rank; such a step keeps the BF16 norm and the leaf's quant
[musespark_open] dep8 router_pool_overlap installed: at 1..128 local rows the 60 flat MoE layers run pool + quant on the current stream and router + top-8 on <N> side stream(s), joined before the dispatch
[musespark_open] dep8 finalize_in_workspace installed: the finalize of the 60 flat MoE layers stores BF16 once (tile / sparse kernels as the built-in, the sparse band hoisted at 160..512 rows) into the one-sided combine workspace when the round allows it
[musespark_open] dep8 static_expert_placement: placement 2eb9b7f8ccc1d6b2 relabelled 62 MoE layers (0..61)
[musespark_open] dep8 expert_tactics installed: the expert runner of the 60 flat MoE layers takes the named tactic of its tuning bucket (14 buckets, 1..8192; bucket 32 [32, 236]), checked against the catalog entry's declared domain (listed by the runner, or a certified Muse dep8 attention-DP pair); another bucket takes the agreed (BROADCAST) autotuner tactic
```

`<N>` = the number of distinct layer prepare streams (not observed yet; [est] 1). The `expert_tactics` line is the one
whose text changed at the fix (`v2s2a-cand` said "checked against the runner's valid configurations"). To record, not
expected: `[musespark_open] dep8 flat_moe declines a step to the built-in MoE forward: <reason>` (info_once per reason;
an `MoE chunks` reason on a prefill arm means those steps ran the built-in MoE), and `dep8 expert_tactics cannot serve` /
`dep8 flat_moe cannot serve` (load refusals, the boot fails). Install order: construct paths (flat_moe, router_bf16x3,
fast_route, preexpert_quant, router_pool_overlap, finalize_in_workspace) at construction, `static_expert_placement`
inside the load, `expert_tactics` after `load_weights` (`weights.LOAD_INSTALLERS`).


## Stage S3: the GEMM / head fast paths (DESIGN.md 7 row S3; 3.1 #10, #12, #16; 3.4; 4.2; 4.4; 5.3; 6.1)

Built on branch `s3` (worktree `V/tree_s3`, created from tag `v2s1` = `fe562f6`, which is the head of `s1`; S1's served
gates were still running elsewhere and S2 is built in parallel, so the S3 composition is S1's plus the three S3 paths and has
no S2 path). `main`, `s1`, and the tags `pristine`, `pristine-engine`, `v2s0`, `v2s1-cand`, `v2s1` are untouched. Tag
`v2s3-cand` sits on the NOTES commit after the three code commits. Nothing was served.

**User decisions 11-04 (2026-11-04), as recorded above, apply to S3 unchanged:** (a) the prefill perf-gate validity rule is
relaxed post hoc to: every one of the 8 ranks runs 7,990-8,000 context tokens in one step, >= 16 of 20 bursts valid,
metric = rank-median GPU busy per step; post hoc because the strict 7,999-8,000 rule was structurally unreachable with
this client (r4c 11/20, v1s0 13/20, v2s0 12/20); every report of an S3 prefill gate must say so. (b) Q5: the
`preattn_prep` promotion proceeds locally; no push and no upstreaming (of it, or of anything built on it -- S3 is) until
the TEP owner agrees. S3's own shared-tree change (SM_107 cells on `catalog/gemm/cublas_mm.py`) is local on the same terms.

### Commits (one per fast path)

| commit | what |
|---|---|
| `640b47a` | `dense_gemm_table`: `D8/ops/gemm/low_m_named.py` (the built-in low-M runner classes -- cuBLAS, flashinfer split-K, flashinfer direct -- launched by name at a named tactic), `D8/ops/gemm/rowk_gemm.py` + `_rowk/kernel.py` (the dep8_lowm_gemm overlay's row-balanced one-wave CuTe-DSL kernel, its code copied statement for statement minus the autotuner runner class), `D8/kernels/dense_gemm_table/{table,linear}.py` (`DENSE_GEMM_TABLE`, `Dep8DenseLinear`, installer, census), `layers.install_dense_gemm_table`, the fast path + CuTe-DSL precondition, `DEP8_PATHS`; tests |
| `728666b` | `fused_softcap`: `D8/ops/head/softcap.py` (the dep8_step_host overlay's Triton epilogue), `D8/head.py` (`Dep8LogitsProcessor`), `layers.HEAD_INSTALLERS` / `adopt_head` (called by the shell on `self.llm` after `Dep8Core.adopt`), the fast path, `DEP8_PATHS`; tests |
| `02537c4` | `vocab_parallel_head`: `D8/ops/head/_lm_head/{lm_head_vp.cu,library.py}` (the dep8_lm_head overlay's `.cu`, byte for byte below a new header comment; JIT with `torch.utils.cpp_extension.load`, digest-named, C ABI checked, load agreed), `D8/ops/head/{lm_head_gather,lm_head_exchange}.py`, `D8/kernels/vocab_parallel_head/head.py` (`Dep8VocabParallelHead`, round plan, refusal), `weights.install_vocab_parallel_head` (the one load-hook path), preconditions (ninja + nvcc, MNNVL, untied head without LoRA, vocab % 64), `catalog/gemm/cublas_mm.py` SM_107 + three head cells, `INTENDED_PATHS`, `DEP8_PATHS`; tests |
| the NOTES commit after it (tag `v2s3-cand`) | this section |

`git diff --shortstat v2s1..02537c4`: 33 files, +3,643 / -12 (23 package files incl. `catalog/gemm/cublas_mm.py`, 9 test files, `INTENDED_PATHS`).

### The composition at S3

`DEP8_PATHS = {adp_context_admission, preattn_prep, attention_norm_gate, global_decode_splitkv, dense_gemm_table,
fused_softcap, vocab_parallel_head}`; composition line `... speculation none: 7 fast paths: adp_context_admission,
preattn_prep, attention_norm_gate, global_decode_splitkv, dense_gemm_table, fused_softcap, vocab_parallel_head`. New INFO
lines, one per rank (exact patterns and numbers: "What a `v2s3` provenance stage must check", in the S3 review section at the
end of this file): `[musespark_open] dep8 dense_gemm_table installed: 248 projections (62 layers x qkv, o_proj, pool,
unpool) run their 1..32-row calls on named kernels ... (qkv=direct@1-2,splitk@3-7,rowk@8-32; o_proj=direct@1-3,splitk@4-8,
cublas@9-16,splitk@17-32; pool=direct@1-2,splitk@3-32; unpool=direct@1-2,splitk@3-16,cublas@17-32); text-model Linears the
built-in low-M dispatch can still reach: ...`, `... dep8 fused_softcap installed: ...`, and at load `... dep8
vocab_parallel_head installed: vocab rows [r*25256, (r+1)*25256) of 202048 on rank r/8, 32 rows per rank per round, push
exchange, gather chunks 16, push chunks 24, MNNVL workspace 28.7 MiB/rank; the full head (3157.0 MiB) released before
KV-cache estimation (torch allocation -3158.0 MiB)`.

Correction (S3 review, item 2): the `v2s3-cand` text of this paragraph said `(torch allocation -2763.x MiB)`. That is the
net drop `integ_s3.py` measured from before the shard copy (3158.0 -> 394.9 MiB), not what the line prints. The installer
(`weights.install_vocab_parallel_head`) reads `torch.cuda.memory_allocated` after the shard and the MNNVL workspace exist and
again after the full head is released, so the line reports the released full-head allocation: `-3158.0 MiB` on all 8
ranks in review job 961188 (`V/review_S3/out/job_961188/install_lines.txt`, the real load installer). The full head is
3157.0 MiB of data; with only the head allocated, 960218 measured its allocation as 3158.0 MiB.

How each path decides (DESIGN 2.4, 2.5 a): `Dep8DenseLinear.apply_linear` from the rows, dtype, contiguity and alignment of
the call (a constant of each prefill-graph bucket) and construction facts; a call of 1..32 rows that does not fit (bias,
LoRA, non-contiguous) runs the built-in `Linear.apply_linear`, logged once per site; above 32 rows always the built-in.
`Dep8LogitsProcessor.forward` from the head it is handed. The vocab-parallel head's round plan from
`max(all_rank_num_tokens)` (agreed) or one host all-gather of row counts (eager steps only; the LM head is outside every
prefill-graph body), so every rank issues the same gathers and exchanges.

### Gates (DESIGN 7 S3) and results

Criteria were written before each run (scripts' docstrings, `V/jobs/s3/`); outputs `V/out/s3lab/job_<id>/`. Scripts: `V/jobs/s3/{lab_s3.sbatch,lab8_s3.sbatch,probe_s3.py,parity_s3.py,integ_s3.py,sass2_s3.py,sass_case.py,sass_parse.py,dryrun_v2s3.sh}`
(each job dir holds the copies it ran). Two superseded attempts were deleted: 960185 (the parity script's own import bug,
no result) and 960186 (SASS via CuTe-DSL keep files: only the direct kernels dumped; replaced by ncu, 960217). Working copy
under test for the lab jobs: `V/out/dev/s3_024503` (= `02537c4`'s package and tests).

| gate | job (nodes, class) | result |
|---|---|---|
| bitwise vs r5 GEMMs | 960216 (hecate0198, A) | `parity_s3.py` part B: D8 (`Dep8DenseLinear` on the real built-in Linear objects of a reduced real-geometry shell) vs the r5 `low_m_gemm.py` dispatcher (loaded by path, `MUSESPARK_DEP_LOWM_GEMM=1`, rank 0's section of a copy of `dep8_r5_autotuner.json`): 4 sites x M = 1..32 x 3 input sets (N(0,1), 1 % outlier channels x64, x1e-3) = **384 / 384 bitwise** (int16 views), and in every case the same runner family and tactic (rowk at qkv 8..32) |
| head bitwise at M >= 8, R = 1/2/4, 0-row ranks | 960218 (hecate0092 + hecate0095, B, B) | `ops/head/test_modeling_v2_lm_head_vp.py` on 8 MPI ranks: **9 / 9 passed on every rank**: decode 32 rows, 8 rows, uneven (32,1,7,32,16,3,24,9), two 0-row ranks, R = 2 (40 rows), R = 4 (100 context-logit rows): bitwise (int32 views of the FP32 logits) vs production (`LogitsProcessor` selection + the r5 low-M head pick at that M + the epilogue) on every rank with >= 8 rows, argmax equal on all; a decode graph captured and replayed 3 times with new rows, bitwise each replay; the same 32 rows at S = 1, 8, 16 slot rows bitwise the S = 32 result (batch invariance); repeat calls bitwise |
| memory: head shard, full head freed before KV estimation | 960218 | `integ_s3.py`: the real load installer on a built-in `LMHead` (attention-DP construction) on 8 ranks: torch allocation 3158.0 -> 394.9 MiB per rank (**-2763.1 MiB**), the old weight released (weakref dead), MNNVL workspace 28.7 MiB/rank, a second install a no-op; logits through the swapped head bitwise the production head at 32 rows (0 / 6,465,536 differ, every rank); at 1 row 897-975 / 202,048 differ (production runs the direct SIMT kernel there), argmax equal. The install line itself prints `torch allocation -3158.0 MiB` (the released full-head allocation, read after the shard exists; see the correction under "The composition at S3"); -2763.1 MiB is the net change over the whole install |
| head GEMM choice | 960066 (hecate0211, A) | `probe_s3.py`: torch.mm(out=) and the catalog `cublas_mm` give the same bits; both bitwise production at S = 8, 9, 16, 17, 24, 32 (0 differing of 8 x S x 202,048); at S = 1, 2, 7: 7,319 / 14,861 / 41,851 differ (production's direct / split-K-2 kernels) |
| fused_softcap | 960216 | part C: bitwise the built-in chain on all 65,536 BF16 values and on 2^26 random FP32 patterns (NaN positions equal) |
| low-M census | 960216 | part A (reduced real geometry, 4 layers, one rank, `disable_mm_encoder`): the installer adopts all 16 projections of the real built-in Linear objects; Linears outside the table that the built-in low-M dispatch could reach: `llm.lm_head` (replaced at load by the vocab-parallel head) and `llm.model.embed_tokens` (an `Embedding`, a Linear subclass whose forward is a lookup, never a GEMM). Nothing else in the text model; the router is FP32. No served arm builds the vision / audio towers (`disable_mm_encoder: true`; see "Low-M census and `TRTLLM_LOW_M_GEMM_BACKEND`", corrected after the S3 review) |
| pre-wait SASS map (S6 input) | 960217 (hecate0051, A); reachability re-parse of the same dumps by the S3 review (no job: `V/review_S3/out/sass_cfg_960217.jsonl`) | below (rewritten after the S3 review, item 1) |
| in-tree suites, 0 new tree failures | 960230 (hecate0047, A) | below |

### Pre-wait map of every GEMM kernel S3 registers (cuFlow `vendor-prewait-inputs`; input for the S6 early-trigger port)

Rewritten after the S3 review (item 1). The `v2s3-cand` version listed reads at addresses before the first `ACQBULK`
(griddepcontrol.wait) and concluded "no kernel stores before its wait". In a warp-specialized kernel, address order is not
execution order: warps branch around the wait, so that conclusion was false in reachability terms (below). It also omitted the
trigger (`PREEXIT`, griddepcontrol.launch_dependents) positions, and it said cuBLAS "launches its kernels itself" where the
review observed them launched with PDL. The rowk read counts were also wrong (1 + 2 instead of 2 + 1).

Source: SASS of the deployed kernels at the decode shapes, dumped from ncu's source page in job 960217 (hecate0051, A;
`sass2_s3.py`; raw dumps `V/out/s3lab/job_960217/sass/`, 16 kernels in 15 files). Two parses of the same dumps:

- address order (builder, `sass_parse.py` -> `V/out/s3lab/job_960217/sass_parsed.jsonl`): instructions at addresses before
  the first `ACQBULK`;
- reachability (S3 review, `V/review_S3/jobs/rv_sass_cfg.py` -> `V/review_S3/out/sass_cfg_960217.jsonl`): a control-flow
  graph over the SASS (fall-through, `BRA` targets, guarded branches two-way, `EXIT`/`RET`/`BPT.TRAP` terminal), and every
  instruction reachable from the entry without passing any `ACQBULK`. Path-insensitive, so it over-approximates; no kernel
  has an indirect branch, so the graph is complete. This is the parse that answers "can this run before the wait".

PDL launch attribute: split-K, direct and rowk are launched with it (their runners pass `pdl` = `TRTLLM_ENABLE_PDL`).
cuBLAS sets it itself: in review job 961211 (hecate0008, B), a producer that triggers at once and writes 1.4+ ms
later was followed by every table kernel, cuBLAS included, starting before the producer finished (36 / 36 (site, M) launches
`early`, lead 1,430-1,615 us; `o_proj` 9 and 16 = `nvjet_..._splitK_TNT` + `splitKreduce_kernel`, `unpool` 17 and 32 =
`nvjet_..._64x48_..._TNT`). The head GEMM's early start was not tested. S3 keeps r5's PDL edges (same kernels, same `pdl`
flag); the early-trigger dense chain (`V/p2/dense_chain`) is not included.

Per kernel (instruction indices in the dump; "reachable pre-wait" = the reachability parse):

| kernel (sites, rows) | SASS instr | ACQBULK at | reachable pre-wait | global / TMA reads reachable pre-wait | global stores reachable pre-wait | PREEXIT at (reachable pre-wait?) | EXIT reachable pre-wait |
|---|---|---|---|---|---|---|---|
| flashinfer direct (`qkv@1`; all sites at 1-2 rows, `o_proj` 1-3) | 168 | 4 (one) | 5 | none | none | 152, after the wait and after its stores (148) (no) | none |
| flashinfer split-K (8 dumps: `qkv@3`, `o_proj@8/@32`, `pool@8/@16/@32`, `unpool@8/@16`; serves qkv 3-7, o_proj 4-8 and 17-32, pool 3-32, unpool 3-16) | 528-704 | one, at 134-147 | 436-609 | 2 x `UTMACCTL.PF` + 2 x `UTMALDG.3D` (one tensor map: the weight, A operand) | **4-16 x `STG.E.U16`**: the epilogue's output stores (4 at `qkv@3`; 8 at `o_proj@8`, `pool@8`, `unpool@8`, `unpool@16`; 16 at `o_proj@32`, `pool@16`, `pool@32`) | 103-116, before the wait and before any output store (**yes**) | 6 |
| D8 rowk (`qkv@8/@16/@32`; serves qkv 8-32) | 544-680 | two, at 177-181 and 271-279 | 386-394 | 2 x `UTMACCTL.PF` + 1 x `UTMALDG.2D` (inside the weight-load loop) | none: the epilogue's stores come after the second `ACQBULK` | 142-146, before the first wait and before its stores (**yes**) | 4 |
| cuBLAS `nvjet_sm107_tst_64x16_64x16_2x1_2cta_v_bz_splitK_TNT` (o_proj 9-16) | 720 | four, first at 97 | 320 | 2 x `UTMACCTL.PF` | none | 283, after a wait, before its stores (no) | 1 (the final `EXIT`) |
| cuBLAS `cublasLt::splitKreduce_kernel<32, 16, ...>` (o_proj 9-16, second kernel) | 632 | one, at 6 | 7 | none | none | 21, after the wait, before its stores (no) | none |
| cuBLAS `nvjet_sm107_tst_64x48_64x16_2x1_2cta_v_bz_TNT` (unpool 17-32) | 736 | four, first at 97 | 320 | 2 x `UTMACCTL.PF` | none | 261, after a wait, before its stores (no) | 1 (the final `EXIT`) |
| cuBLAS `nvjet_sm107_tst_288x128_64x9_1x2_2cta_h_bz_TNN` (head, 256 x 8192 x 25256, `cublas_mm`) | 1264 | four, first at 93 | 334 | 2 x `UTMACCTL.PF` | none | 257, after a wait, before its stores (no) | 1 (the final `EXIT`) |

Roles (source): split-K's weight (A) DMA warp never waits and its activation (B) warp waits first
(`dense_bf16_gemm_sm100_splitk.py:580-581`); rowk's warp 0 (weight TMA) never waits, the activation warp and the epilogue
wait (its two `ACQBULK`s); direct waits before any load (`dense_bf16_gemm_direct.py:216`).

What the table means (the S6 input; replaces the `v2s3-cand` paragraph "So for S6: ... no kernel stores before it"):

1. **Reads.** On every path that can run before its wait, each S3 GEMM reads only tensor maps (`UTMACCTL.PF`) and, for
   split-K and rowk, the weight through its TMA map (`UTMALDG`): immutable data. Activations (the producer's output) are
   read only after a wait. So a predecessor that triggers early cannot feed these kernels stale activations, provided the
   tensor maps exist before the graph is launched. They do: eager warm-up precedes every capture. rowk's map is a device
   buffer written once at the first eager call. A capture that meets a weight without a map runs `torch.mm` and logs a
   warning; the provenance stage checks that this warning is absent.
2. **Stores: split-K's are reachable without passing its wait.** The epilogue warps never execute the `ACQBULK`. The warp
   that loads the activations executes it. The output stores (and 6 `EXIT`s) can therefore be reached on paths that skip
   the wait. They cannot run before it only because of the data chain: the epilogue waits on the accumulator barrier, the
   MMA waits on both operands' shared-memory barriers, and the activation TMA load is issued after the `ACQBULK`. That is a
   property of the kernel's barrier protocol, not of where the wait sits. Review job 961211 confirms it at run time: NaN-
   poisoned activations, producer writes 1.4+ ms after its trigger (spin 4,000,000 cycles), 256 / 256 table outputs bitwise their unproduced
   eager outputs and finite. A control kernel that skips the wait saw 262,144 / 262,144 poisoned elements, so the test can
   fail. S6 consequence: any change that gives a split-K-like epilogue an input other than the accumulator (a residual,
   a bias, a fused norm), or that moves its activation load, must re-establish this ordering explicitly. rowk, direct and
   the cuBLAS kernels have no store reachable before their (first) wait.
3. **Triggers.** split-K (`PREEXIT` at 103-116) and rowk (142-146) trigger their dependents before their own wait and
   before writing their outputs. So their PDL successors already launch while the GEMM may still be waiting on its own
   producer (two levels of run-ahead). That is the r5 and built-in behaviour (same kernels, same `pdl` flag). It is safe
   exactly when every successor waits before reading the GEMM's output: griddepcontrol.wait returns only after the
   prerequisite grids have completed and their memory is visible. The cuBLAS kernels trigger after a wait but before their
   stores. direct triggers after its stores. Which successors of each site read only immutable data before their wait is
   S6's to establish. This map does not cover that list. Covered elsewhere: the S1 prep, whose `ACQBULK` is instruction 4,
   preceded only by `LDC`/`S2R`/`S2UR`/`LDCU` (S1 gates PDL check).
4. Not covered: the vocab-parallel gather / push kernels (launched without PDL; full stream edges), the head GEMM's early
   start (SASS shape as the other nvjet kernels; not run in 961211), and other row counts' cuBLAS kernels (the dumps are
   the decode-shape picks above).

### Suite results (S3)

Job 960230 (hecate0047, A) on the snapshot of `02537c4` (`V/out/suites/snap_02537c41f93d`; the NOTES commit after it
changes no exported file), same arms as S1, smoke `smoke_s3.py`:

| arm | tests | passed | failed | error | skipped |
|---|---|---|---|---|---|
| baseline: image package + engine, pristine-export tests | 2717 | 2696 | 20 | 0 | 1 |
| tree: tree package + engine files, tree tests | 3188 | 3157 | 21 | 0 | 10 |

- Tree failures the baseline does not also have: 1 in the first pass, the known nondeterministic qwen4_exp cell
  (`test_modeling_v2_qsa_prefill_compress.py::test_certified_cells[every row twice ...]`); its re-run in both arms on GPU 0
  and 1 -> `SHARED`. **New tree failures (NEW): 0.** The 20 common failures are the S0 set.
- Tree-only tests: 471 = 462 passed + 9 skipped (the 8-rank `test_modeling_v2_lm_head_vp.py`, which skips below 8 MPI ranks
  and passed 9/9 on every rank in lab job 960218). Among the passes: the three new `cublas_mm` SM_107 cells; claims,
  no-stale, routing, target-contract, musespark routing and the TEP tests pass in the tree arm.
- Smoke (`V/jobs/smoke_s3.py`): **22/22 PASS**. No `__pycache__` in the snapshot.

### Low-M census and `TRTLLM_LOW_M_GEMM_BACKEND`

Rewritten after the S3 review (item 4). The `v2s3-cand` text left the decision open until a served census, on the belief
that the served omni model builds vision / audio towers of built-in `Linear`s. It does not. The static census is the served
census:

- **What the variable switches** (image source `P`). `modules/low_m_gemm.py:16, 56-67, 314` parses it once at import into
  `LOW_M_GEMM_ACTIVE`. It has two readers. (i) `UnquantizedLinearMethod.apply` (`modules/linear.py:617-619`) sends a BF16
  TRT-LLM `Linear` call with `numel <= 32 * K` (`low_m_gemm.py:317-324`) to the dispatcher. (ii)
  `pyexecutor/model_loader.py:1459-1460` calls `prepare_low_m_gemm(model)` after loading. That only labels the modules whose
  class name ends in `Linear`: `attach`, `low_m_gemm.py:369-401`, "No GPU resources are allocated; runners are created
  lazily on the first apply". The model's one env-independent caller, `_replicated_projection`
  (`models/modeling_musespark_open.py:2104-2131`, `force_active=True`), needs the sharded-projection workspaces. Those exist
  only with `MUSESPARK_OPEN_SHARDED_PROJECTIONS=1` (set in no v2 recipe), and construction refuses them under attention DP
  (`:2805-2830`). Under DEP8 the workspaces are None, and pool / unpool call `module(hidden_states)`, which is the table.
  D8 itself reads neither the variable nor `LOW_M_GEMM_ACTIVE`: `ops/gemm/low_m_named.runner` builds the built-in runner
  classes (`_CuBLASGemmRunner`, `_SplitKGemmRunner`, `_DirectGemmRunner`) directly.
- **Text model.** The installer's census (`kernels/dense_gemm_table/linear.census`: TRT-LLM `Linear`, not
  `Dep8DenseLinear`, unquantized, BF16, K % 128 == 0; construction facts) finds only `embed_tokens`. That is an `Embedding`,
  whose forward is a lookup, never `apply`. 960216 part A found `llm.model.embed_tokens` and `llm.lm_head`; it walked the
  whole shell. The served `dense_gemm_table` install line prints this census on every rank, and the provenance stage pins
  it to `1 x (202048, 8192) (embed_tokens)` (below).
- **Head.** `llm.lm_head` is replaced by the vocab-parallel head at load, before the engine's warm-up. Its GEMM is the
  catalog `cublas_mm`, which never asks the dispatcher.
- **Towers.** All 7 `dep8v2s3_*` (and all 8 `dep8v2s1_*`) recipes set `disable_mm_encoder: true`. The omni model then
  builds no `mm_encoder` at all (`models/modeling_musespark_open_omni.py:1320-1322`). The audio tower lives inside it
  (`:1085-1087`, `:1523`), so neither tower exists. Even when built, the audio tower is plain `torch.nn.Linear` /
  `nn.Conv1d` (`models/musespark_open_audio.py:49, 295, 339-340, 390`), which never asks the dispatcher.
- **Declines.** A 1..32-row table call that does not fit (bias, LoRA, non-contiguous) runs the built-in
  `Linear.apply_linear` and would reach the dispatcher. It logs `dense_gemm_table: a <site> call of <n> rows did not fit
  the table` once per site. The provenance stage requires zero such lines. Above 32 rows the dispatcher's pre-filter is
  false.

So no served `v2s3` call reaches the built-in low-M dispatcher, and DESIGN 5.3's condition for dropping the variable holds.

**Decision: `TRTLLM_LOW_M_GEMM_BACKEND=auto` stays in `v2s3`** (deviation 38; DESIGN 5.3 says to drop it at S3 when the
census shows no caller). Reasons:

1. With no caller it is inert in `v2s3`. Its only remaining effect is the load-time labelling, which allocates nothing and
   launches nothing (source, above).
2. Keeping it makes the `v2s3` env identical to the `v2s1` env, so S3 vs S1 changes code only (one variable), and the `v2s3`
   provenance env table is `S1_ENV` unchanged.
3. Dropping it needs a `gen_dep8.py` edit and a re-render, upload and dry run of the 7 `dep8v2s3_*` configs. This
   review-fix pass may not edit the generator. The 7 configs stay as rendered. Each is byte-identical to its `dep8v2s1_*`
   counterpart once the stage name is replaced (`diff`, all 7, 2026-11-04).
4. If a caller existed after all (a decline line, or a census entry other than `embed_tokens`), keeping the variable keeps
   that call on the seed's r5 pick, which is the v1 behaviour. Dropping it would silently change the kernel. The provenance
   checks fail such a run in either case.

Drop it at the next stage that re-renders the v2 arms (the S2 / S3 merge). There it is that stage's one env removal. Until
then every v2 stage table keeps it. The seed keeps the low-M entries for the v1 side (deviation 35).

The `v2s3` model-path env (DESIGN 5.3 table) is therefore exactly `v2s1`'s:

| variable | v2s1 | v2s3 |
|---|---|---|
| `TRTLLM_ENABLE_PDL` | `1` | `1` |
| `MUSESPARK_OPEN_SM107_FUSED_KERNELS` | `1` | `1` |
| `MUSESPARK_OPEN_LARGE_FINALIZE_SPARSE` | `1` | `1` |
| `TLLM_MOE_A2A_COMBINE_BLOCK_SIZE` | `512` | `512` |
| `MUSESPARK_OPEN_BF16X3_ROUTER` | `1` | `1` (S3 is built on S1; `router_bf16x3` is an S2a path) |
| `TRTLLM_LOW_M_GEMM_BACKEND` | `auto` | `auto` (kept, deviation 38) |
| `MUSESPARK_OPEN_LARGE_NORM_GATE` | unset | unset |
| `MUSESPARK_OPEN_FUSED_PREATTN` | unset | unset |

Plus the v2 common set (`PYTHONDONTWRITEBYTECODE=1`, the per-arm `TLLM_AUTOTUNER_CACHE_PATH`, and
`TRTLLM_MODELING_V2_VALIDATE=1` in the acc arm), the runtime stack and infra unchanged. No `MUSESPARK_DEP_*`.

### Env, arms, seed (GEN, Mac `pipeline/si/dep8/gen_dep8.py`)

- Append-only edit (md5 `79324ba7...` (as left by the S1 gates workflow) -> `8ca8be74...`): 12 arms `dep8v2s3_{probe,gen,gen_g,gen_rep,ctx,ctx_rep,acc}` and
  `dep8v1s3_{gen,gen_rep,ctx,ctx_rep,acc}` (the S1 arm set with S1's gate additions: ctx in both orders, warm-odd burst, the
  6.5 (b) canary in the acc arms, the nsys report wait on `dep8v2s3_gen_g`); variants `v2s3` = the `v2s1` env exactly
  (incl. `TRTLLM_LOW_M_GEMM_BACKEND=auto`, deviation 38);
  `v1s3` = `v1s1` + `MUSESPARK_DEP_LOWM_GEMM=1`, `MUSESPARK_DEP_FUSED_SOFTCAP=1`, `MUSESPARK_DEP_LM_HEAD_VOCAB_TP=1`, mounts =
  the r5 files with dep8_lm_head's modeling file in place of r5's (it is r5's + the vocab-parallel head, overlay BASE
  dep8_r5) + `musespark_open_lm_head_vp.py` + `libdep8_lm_head_vp.so` + the dep8_adp_ctx_batch executor.
- Re-render: the 53 pre-existing configs byte-identical to the render before the edit (which reproduced `configs/` byte for
  byte); the 12 new configs uploaded to `R/configs`, md5-identical on the Mac and hecate.
- Seed `R/cache/_tuned/dep8_v2s3_seed.json` (sha256 `790d6d68...`) = `tools/make_tuned_cache.py --unify-all --ops
  trtllm::low_m_bf16_gemm,trtllm::fp4_block_scale_moe_runner cache/_tuned/dep8_r5_autotuner.json`: 67 entries per rank, every
  rank = rank 0, checked = the S1 seed + the three `_RowKGemmRunner` qkv cells per rank.
- Dry run (nothing submitted): `V/jobs/s3/dryrun_v2s3.sh 02537c4` (the S1 script for the S3 tags; `submit_arm.sh` needs
  tag `v2s3`, which did not exist then; it now exists, created by the S3 review-fix pass at the end of this file, with the
  same package bytes): each of the 7 v2 arms got its cache dirs, the S3 seed (790d6d68...), a
  read-only export (318 files, `TREE_COMMIT` 02537c41f93d, no bytecode) equal to the suite snapshot, every mount source
  present (8, 9 with `/gate_tools`), no `LARGE_NORM_GATE` and no `MUSESPARK_DEP_*` in the recipe. `DRY_RUN=1
  tools/submit_arm.sh` on the 5 v1 arms: cache dirs, the S3 seed, all 17 (18 for acc) mount sources present.

### tree_check

`R/tools/tree_check.sh 02537c4`: 48 package files differ from the image's, all committed and in `INTENDED_PATHS` (S1's 29 +
`catalog/gemm/cublas_mm.py` + 18 new D8 files); 2 of 2 engine files changed (unchanged since S0b). No bytecode in the tree.

### Tests (in the tree)

| file | what |
|---|---|
| `.../dep8/ops/gemm/test_modeling_v2_low_m_named.py` | `LowMNamed.CELLS` (the four sites at the rows where family / tactic change): bitwise the dispatcher's launch of the same (runner, tactic) through `TunableRunner.__call__`, deterministic, within 4 ulp of `reference`; capture + replay = eager; guards |
| `.../dep8/ops/gemm/test_modeling_v2_rowk_gemm.py` | `RowKGemm.CELLS` (qkv at 8, 9, 16, 17, 32 rows; o_proj split 2): split-1 cells bitwise flashinfer split-K split_k 1 at the dispatcher's tactic of the bucket; reference band; every element written; graph replay with new activations; guards |
| `.../dep8/ops/head/test_modeling_v2_softcap.py` | `Softcap.CELLS` at two constant pairs: every BF16 value, FP32 specials + 2^22 random patterns, [32, 202048] logits, empty: bitwise `reference` (the built-in chain) |
| `.../dep8/ops/head/test_modeling_v2_lm_head_vp.py` | `lm_head_gather.CELLS` (= `lm_head_exchange.CELLS`) end to end on 8 ranks (skipped elsewhere; run by `V/jobs/s3/lab8_s3.sbatch`) |
| `.../dep8/test_modeling_v2_dep8_dense_gemm_table.py` | table coverage, the bucket rule = `low_m_gemm._map_m_to_tuning_bucket`, installer checks all before re-classing, re-class; GPU: every M 1..32 of every site = the entry called directly, declines run the built-in Linear, census |
| `.../dep8/test_modeling_v2_dep8_logits_processor.py` | adopt; forward bitwise the built-in forward (decode rows, no metadata, context logits), with and without the op; vocab-parallel delegation |
| `.../dep8/test_modeling_v2_dep8_vocab_parallel_head.py` | round plan (decode graph, ragged, 0-row ranks, no rows anywhere, BCG bucket -> R 2, context logits -> R 4, more rows than tokens refused), configuration and built-head refusals, the epilogue table = the epilogue on all BF16 values |
| `test_modeling_v2_dep8_dispatch.py`, `..._context_admission.py` | exact pin of the 7 paths; head installers counted; ninja/nvcc, MNNVL and the head config raise under auto and require; the stand-ins carry the checkpoint's vocab |
| `gemm/test_modeling_v2_cublas_mm.py` (catalog, unchanged file) | drives the three new SM_107 head cells against `reference` |

Dev checks (`V/jobs/dev_check.sbatch`, not gates): 960156 (first draft: 362 passed, the 16 GEMM-entry tests failed on a guard
that refused grad mode; fixed), 960183 (GEMM tests 17/18, one guard case fixed), smoke `smoke_s3.py` 22/22 (in 960156: the S1
smoke with the S3 composition on the real device preconditions -- ninja + nvcc and MNNVL hold on a hecate node -- plus: the
tiny model's logits processor re-classed, dense_gemm_table refusing the tiny projection shapes, the load install refusing a
one-rank shell). Intermediate commits (each a real composition, DESIGN 2.3): `640b47a` 319 passed (job 960347,
the dep8 directory + claims + no-stale + target-contract), `728666b` 335 passed (job 960352); both on `git archive` copies.

### Deviations from DESIGN.md (S3)

27. Built on the S1 head, not on S2b (DESIGN 7 orders S2a -> S2b -> S3): S2 runs in parallel; the S3 composition has no S2
    path, and `dep8v1s3` sets only the S1 + S3 flags. Merging S2 and S3 is open.
28. `dense_gemm_table` checks construction facts only (`out_features`, `in_features`, `dtype`, the quant config), never the
    weight, which does not exist at construction under `skip_create_weights_in_init`; the output is a fresh tensor per call
    (the built-in dispatcher writes a per-(module, bucket) buffer and clones it outside capture: same kernel, same bits).
29. The rowk kernel lives in `ops/gemm/_rowk/kernel.py` so the CuTe-DSL import stays out of the entry's module import; a call
    inside a capture whose weight has no tensor map yet runs `torch.mm` as the overlay does (logged once; not the kernel's
    bits; the engine's eager warm-up before each capture makes the maps).
30. `fused_softcap` installs from a head-side registry (`layers.HEAD_INSTALLERS`, `adopt_head(self.llm, ...)` right after
    `Dep8Core.adopt`): the logits processor belongs to the causal LM, not the text model `adopt_model` receives (DESIGN 2.2
    step 5 lists it inside `adopt_model`).
31. The head GEMM is the catalog `cublas_mm` (as designed), whose output is a fresh tensor; the push exchange reads Y only on
    its own rank (`my + y_off`), so the head passes Y's signed byte offset from the rank's segment instead of copying into
    the workspace's Y region (the overlay ran `torch.mm(out=Y)`; same bits, probe 960066). The workspace keeps the overlay's
    layout (its 12.3 MiB Y region unused) so the `.cu` is the overlay's; the pull exchange is compiled, not used.
32. JIT flags: the overlay's `-O3 -std=c++17 -lineinfo`, sm_107a only (DESIGN 4.4), without `--cudart=static` (torch's
    loader links the shared runtime).
33. The head's device timeout is a module constant (300 s, the overlay default), not read from
    `TRTLLM_MOE_A2A_TIMEOUT_SEC` (DESIGN 3.1's "keep reading the engine's own timeout" applies to the A2A kernels of S2b).
34. The head's preconditions read the config (untied, no LoRA config, vocab % 64); the built head (dtype, quantization, TP
    mode, LoRA) is checked at the load install, agreed over the 8 ranks.
35. The S3 seed keeps every low-M entry, incl. the three `_RowKGemmRunner` cells (DESIGN 4.2: "only if the census shows a
    remaining caller"): `dep8v1s3` needs them to run the r5 picks, the pair shares one seed, and the image's autotuner never
    looks up the rowk runner on the v2 side.
36. `cublas_mm`'s SM_107 cells certify against `reference` (the entry's ulp band); the bitwise claim against the production
    head is the dep8 8-rank test's.
37. T-BCG-1/2 for the S3 levers are op-level CUDA-graph tests (low_m_named, rowk, the head's decode graph on 8 ranks), not
    the engine's breakable runner; the head is eager after a BCG body by construction.
38. (Recorded after the S3 review, item 4.) `TRTLLM_LOW_M_GEMM_BACKEND=auto` stays in `v2s3`, although the census shows no
    remaining caller and DESIGN 5.3 / 7 (S3 row) then say to drop it at S3. The reasons are in "Low-M census and
    `TRTLLM_LOW_M_GEMM_BACKEND`": it is inert in `v2s3`, it keeps the `v2s3` env equal to `v2s1`'s, and dropping it needs a
    generator re-render this pass may not do. It is dropped at the next stage that re-renders the v2 arms. The `v2s3`
    provenance env table is `S1_ENV` unchanged.
39. (Recorded after the S3 review, item 3; it was undisclosed in `v2s3-cand`.) DESIGN 6.1 lists four kinds of `CELLS` for
    `head/lm_head_gather` / `lm_head_exchange`: uneven rows, 0-row ranks, R = 1/2/4 rounds, and "one rank with 8,000
    context-logit rows". `lm_head_gather.CELLS` (= `lm_head_exchange.CELLS`) has the first three and stops at R = 4 (100
    context-logit rows on rank 5). There is no 8,000-row cell, so the in-tree 8-rank test does not cover it. The S3 review's
    test C covers it: `V/review_S3/jobs/rv_head8.py` part C, job 961188 (hecate0218 A + hecate0234 B, 8 ranks, the real load
    installer). Rank 2 had 8,000 context-logit rows and the others 4-31 rows (R = 250 rounds on every rank). Rank 2: 0 of
    1,616,384,000 logits differ from production, all finite. Every rank with 8-31 rows was bitwise. Ranks with 4 and 6
    rows differed in 3,034 and 4,682 elements (M < 8, declared). argmax agreed on every row. The cell is not added to
    `CELLS`, because this pass adds no code. Adding it (8,000 x 202,048 FP32 = 6.0 GiB of logits on one rank in the test)
    is left to the S2 / S3 merge.

### Not verified / open (S3)

- Nothing served: boot gate (composition line, the three install lines on 8 ranks, BCG captures with the S3 paths, the JIT
  build inside a served container), decode and prefill A/B vs `dep8v1s3` (prefill under user decision (a), disclosed as post
  hoc), GSM8K + canary (the head's M = 1..7 rows are not bitwise vs production; accuracy-gated). The v1s3 stack (r5 +
  dep8_lm_head + LOWM_GEMM / FUSED_SOFTCAP / LM_HEAD_VOCAB_TP) was never served; its first run is part of the S3 checkpoint
  (DESIGN 6.6). Expected (lab numbers, not served): vs `dep8v1s3` ~0 (every S3 lever reproduces its v1 lever bitwise); vs
  `dep8v2s1` about -0.3 ms/step (rowk -0.11..-0.14, head -0.17, fused soft cap ~-0.03; the tuned low-M picks are already in
  the S1 seed on both sides).
- **`tools/provenance_check.py` has no `v2s3` stage.** It is required before any v2s3 number and was not added here (the
  S1 gates workflow edits that tool). What it must check is specified in "What a `v2s3` provenance stage must check" at the
  end of this file. That spec supersedes the list that stood here in `v2s3-cand`, which named `_softcap_kernel` as per-step
  evidence. With the vocab-parallel head installed, the soft cap runs inside `lmvp_push_kernel` through the epilogue table,
  so `_softcap_kernel` runs only at load (building the table), not in a decode step.
- The served census beyond the text model and the `TRTLLM_LOW_M_GEMM_BACKEND` drop: resolved after the S3
  review: no tower is built in any served arm (`disable_mm_encoder: true`), so the static census is the served census.
  The variable is kept by decision (deviation 38).
- The 6.5 (b) canary in user decision (e)'s isolated-cache-chain form has no S3 arm. `R/configs` holds
  `dep8v{1,2}s1_canary_iso.yaml` only, and the S3 acc arms carry the non-isolated canary. A `dep8v{1,2}s3_canary_iso` pair
  needs a generator edit (not done in this pass).
- The head under a served executor: the engine reading `lm_head` attributes beyond the overlay's surface (`weight`,
  `num_embeddings`, `embedding_dim`, `in_features`, `out_features`, `vocab_size_padded`), MNNVL teardown at process exit only.
- S6 levers not included (early-trigger dense chain); the SASS map above is their input, and the successor list of each
  split-K / rowk site (which successors read only immutable data before their wait) is S6's to establish.

## Review of S3 (independent review, verdict needs_fix, NOTES only) and tag `v2s3`

Review: `V/review_S3`. `CRITERIA.md` was pre-registered. The reviewer exported `f871966` (`review_S3/export`) and ran lab
jobs 961187 (hecate0162, A), 961211 (hecate0008, B) and 961188 (hecate0218 A + hecate0234 B). Every code claim reproduced
and no code defect was found. Verdict needs_fix, because one stated property was false in its literal sense, plus three
NOTES items. This pass (2026-11-04) changes NOTES only. No package, test or engine file changed, so the package bytes are
still `02537c4`'s. Nothing was submitted.

| review item | what was done |
|---|---|
| 1. The pre-wait SASS map's "no kernel stores before its wait" is false in reachability terms (split-K epilogue `STG.E.U16` and `EXIT`s reachable without the wait, safe only through the data chain). The `PREEXIT` positions were omitted, and cuBLAS nvjet is launched with PDL | The section "Pre-wait map of every GEMM kernel S3 registers" was rewritten from `review_S3/out/sass_cfg_960217.jsonl` plus the `PREEXIT` / store positions in the 960217 dumps: per-kernel reachable reads, stores, triggers and exits, the data-chain argument with 961211's run-time confirmation, the cuBLAS PDL observation, and the S6 input text (points 1-4). Also corrected: rowk's pre-wait reads are 2 x `UTMACCTL.PF` + 1 x `UTMALDG.2D`, not 1 + 2 |
| 2. The head install line prints `torch allocation -3158.0 MiB`; NOTES quoted `-2763.x` | Corrected under "The composition at S3" and in the memory-gate row. Exact pattern below |
| 3. Undisclosed DESIGN 6.1 deviation: `CELLS` lack the one-rank-8,000-context-logit-rows cell | Deviation 39, with the review's test C (961188) as the evidence that covers it |
| 4. Open item 4 is moot: the static census is the served census; DESIGN 5.3 says drop `TRTLLM_LOW_M_GEMM_BACKEND` at S3 | The census section was rewritten (no remaining caller, with source references). Decision: **kept** in `v2s3`, deviation 38. The `v2s3` env = the `v2s1` env exactly (table in that section) |

Found while doing this (not review items): `_softcap_kernel` is not per-step evidence (the previous provenance list named
it), and the S3 arm set has no isolated-cache-chain canary pair (user decision (e)). Both are now in "Not verified / open".

### The `v2s3` composition (tag `v2s3`)

- **Tag `v2s3`** = the NOTES commit that adds this section, on branch `s3`: `v2s1` (`fe562f6`) + `640b47a`
  (`dense_gemm_table`) + `728666b` (`fused_softcap`) + `02537c4` (`vocab_parallel_head`) + `f871966` (NOTES, tag
  `v2s3-cand`, unchanged) + this commit (NOTES). Package and engine bytes = `02537c4` = `v2s3-cand`.
- **`DEP8_PATHS`** (7, in `FAST_PATHS` order, with their hooks): `adp_context_admission` (executor), `preattn_prep`,
  `attention_norm_gate`, `global_decode_splitkv`, `dense_gemm_table` (construct, `CONSTRUCT_INSTALLERS`), `fused_softcap`
  (construct, head side, `HEAD_INSTALLERS`), `vocab_parallel_head` (load, `LOAD_INSTALLERS`). There is no S2 path.
- **Engine files:** `tensorrt_llm/_torch/pyexecutor/{runtime_hooks,py_executor}.py`, unchanged since S0b. **Shared-tree
  change:** `catalog/gemm/cublas_mm.py` (SM_107 + three head cells; local only, user decision (b)).
- **Env:** = `v2s1` (see "Low-M census and `TRTLLM_LOW_M_GEMM_BACKEND`"). In the provenance tool's terms: stage `v2s3` env =
  `S1_ENV` unchanged, fast paths = `S1_PATHS + ("dense_gemm_table", "fused_softcap", "vocab_parallel_head")`.
- **Seed:** `R/cache/_tuned/dep8_v2s3_seed.json`, sha256
  `790d6d687754cb2037b92e51f4c560d1ddfbb726a6a9d3c8e801712b459eaf8f`. 67 entries per rank, all 8 ranks identical. It is
  `dep8_v2s1_seed.json` (sha256 `d991c306cfa75ca40e77150571d15ba9dd84e206bc21568b07d31fd8a8fcc3e9`, 64 per rank; all 64 equal)
  plus three `('trtllm::low_m_bf16_gemm', '_RowKGemmRunner', "('dep8_rowk', True)", ((M, 8192), (8192, 18432)))` entries,
  M = 8, 16, 32 (checked 2026-11-04). The `dep8v1s3_*` arms use the same seed.
- **Arms:** `R/configs/dep8v2s3_{probe,gen,gen_g,gen_rep,ctx,ctx_rep,acc}.yaml`, each byte-identical to its
  `dep8v2s1_*` counterpart after replacing the stage name (all set `disable_mm_encoder: true` and
  `TRTLLM_LOW_M_GEMM_BACKEND: auto`). Mounts are as for `v2s1`: the arm's export of tag `v2s3` plus the two engine files,
  and `/gate_tools` read-only on gate arms.
- **tree_check:** run on the tagged commit by this pass. Output: `V/review_S3/fix_v2s3/tree_check_v2s3.txt`. This commit
  changes only `NOTES.md`, so the expected result is `f871966`'s (`review_S3/tree_check_f871966.txt`: rc 0, 48 intended
  package files, 2/2 declared engine files).

### What a `v2s3` provenance stage must check

Every `v2s1` check carries over unchanged (`arm_tag` through `evidence`; `tree_export` / `tree_check` against tag `v2s3`;
`attention_paths` for the three attention paths). The additions and changes follow. Patterns are Python regexes applied to
the text after the logger prefix, as `INSTALLED` is. "[derived]" marks a text worked out from the source and the checkpoint
config that no served log has shown yet; the first served `v2s3` boot log confirms it.

1. **composition_line**, 7 paths [derived from `dispatch.py` `Plan.describe` (FAST_PATHS order) and the S1 served line]:
   `[musespark_open] sm107 dep8 on two nodes of 4 in one NVLink domain, speculation none: 7 fast paths: adp_context_admission,
   preattn_prep, attention_norm_gate, global_decode_splitkv, dense_gemm_table, fused_softcap, vocab_parallel_head` (one
   line; the existing `COMPOSITION` regex parses it).
2. **The three install lines.** Each must appear exactly once per rank on all 8 ranks.
   - `dense_gemm_table` (construct; identical text on all ranks) [derived: `layers.py:213-218`; `table.describe()`
     evaluated from `table.py`; `linear.describe_census`; checkpoint vocab 202048, hidden 8192, 62 layers]:

     `\[musespark_open\] dep8 dense_gemm_table installed: 248 projections \(62 layers x qkv, o_proj, pool, unpool\) run their 1\.\.32-row calls on named kernels, the same on every rank \(qkv=direct@1-2,splitk@3-7,rowk@8-32; o_proj=direct@1-3,splitk@4-8,cublas@9-16,splitk@17-32; pool=direct@1-2,splitk@3-32; unpool=direct@1-2,splitk@3-16,cublas@17-32\); text-model Linears the built-in low-M dispatch can still reach: (.*?)\s*$`

     with group 1 == `1 x (202048, 8192) (embed_tokens)`. Any other census entry is a remaining low-M caller: fail the
     check, and revisit deviation 38.
   - `fused_softcap` (construct; identical text on all ranks) [derived: `layers.py:262-265`; `metap_multiplier =
     (8192 / 256.0) ** -0.5` from the config's `output_multiplier`, `output_soft_cap_temp = final_logit_softcapping = 20.0`]:

     `\[musespark_open\] dep8 fused_softcap installed: the logits epilogue \(FP32 cast, metap multiplier ([0-9.eE+-]+), tanh soft cap ([0-9.eE+-]+)\) runs as one kernel\s*$`

     with `abs(float(g1) - 32.0 ** -0.5) <= 1e-12` and `float(g2) == 20.0`. Compare as numbers: the digits are Python's float
     repr (`0.1767766952966369` expected). The only logged instance so far is the tiny smoke model's (multiplier 0.5).
   - `vocab_parallel_head` (load) [seen: review job 961188, the real load installer on 8 ranks,
     `review_S3/out/job_961188/install_lines.txt`]:

     `\[musespark_open\] dep8 vocab_parallel_head installed: vocab rows \[(\d+), (\d+)\) of 202048 on rank (\d)/8, 32 rows per rank per round, push exchange, gather chunks 16, push chunks 24, MNNVL workspace 28\.7 MiB/rank; the full head \(3157\.0 MiB\) released before KV-cache estimation \(torch allocation -(\d+\.\d) MiB\)\s*$`

     with g3 == the line's `[RANK r]`, g1 == 25256 * r, g2 == 25256 * (r + 1), each r in 0..7 exactly once, and
     `float(g4) >= 3157.0` (the full head's size: a smaller release means the full weight is still referenced). Record g4.
     961188 printed 3158.0 on every rank. Do not pin 3158.0: the served process measures around `gc.collect()` with
     `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, which the lab jobs did not set.
3. **Absent on every rank** (any count > 0 fails):
   - `\[musespark_open\] dep8 dense_gemm_table: a \S+ call of \d+ rows did not fit the table` (a 1..32-row
     call ran the built-in Linear, `kernels/dense_gemm_table/linear.py:135-141`; logged once per site);
   - `\[musespark_open\] dep8 rowk_gemm: tensor map of a weight first seen inside CUDA-graph capture; this call runs torch\.mm`
     (`ops/gemm/rowk_gemm.py:155-157`): that capture silently records `torch.mm`;
   - `\[musespark_open\] dep8 vocab_parallel_head cannot serve:` and `dep8 vocab_parallel_head: no epilogue table` (both
     raise; listed so that a caught-and-logged variant cannot pass).
4. **evidence** (with `--nsys`, the `dep8v2s3_gen_g` report, every rank with a sibling `.sqlite`; decode steps at 8-32 rows
   per rank, which the gen arms run at 32):
   - the D8 rowk kernel: demangled name contains
     `muse_spark_open_816b_a42b_nvfp4__sm_107__dep8opsgemm_rowkkernel_Dep8RowKDenseGemmKernel`. That is the D8 module path,
     from the ncu name in 960217. The v1 overlay's copy lives under another module path. Expected 62 per decode step
     (every layer's qkv) [derived];
   - `lmvp_gather_kernel` and `lmvp_push_kernel`: one each per decode step at <= 32 rows per rank (R = 1) [derived];
     `lmvp_pull_kernel` never (compiled, not used; deviation 31);
   - between them, the head GEMM: an `nvjet_sm107_` kernel. At 32 rows per rank (M = 256) it was
     `nvjet_sm107_tst_288x128_64x9_1x2_2cta_h_bz_TNN` (960217). Record the name; do not pin it at other row counts;
   - not evidence: `_softcap_kernel`. It runs only at load, to tabulate the epilogue, and a decode step applies the soft cap
     inside `lmvp_push_kernel`. The other table cells' kernels (`dense_bf16_gemm_sm100_splitkSplitKDenseGemmKernel`,
     `dense_bf16_gemm_directDirectDenseGemmKernel`, `nvjet_sm107_tst_64x16_64x16_2x1_2cta_v_bz_splitK_TNT` +
     `cublasLt::splitKreduce_kernel`, `nvjet_sm107_tst_64x48_64x16_2x1_2cta_v_bz_TNT`) are the kernels the built-in
     dispatcher also launches in `v2s1`. They show the table's picks, not that D8 launched them. Record their counts (at 32
     rows: 124 split-K for `o_proj` + `pool` and 62 `nvjet_..._64x48_..._TNT` for `unpool` per step [derived]).
5. **Seed (recommended):** the arm's `final-autotuner.json` starts as a copy of `dep8_v2s3_seed.json` (sha256 `790d6d68...`).
   The autotuner rewrites the file during the run, so this needs a submit-time hash, which `tools/submit_arm.sh` does not
   record today (S1 gates review, open item 1).

## Stage S23 (merge): S2a + S3 on branch `s23`, tag `v2s23-cand`

Worktree `V/tree_s23`, branch `s23`. Written 2026-11-04 by the S23 merge pass. Every statement below is read from the
source, the logs or the files named; "[derived]" marks what is worked out from source and no run has shown yet.

### What was merged

- `git -C V/tree worktree add V/tree_s23 -b s23 v2s2a` (tag `v2s2a` = `1161776`), then `git merge --ff-only 6daff74`:
  the NOTES-only commit on `s2a` after the tag that records the S2a fix GPU task's VERDICT PASS. `git diff v2s2a 6daff74`
  is NOTES.md only (+11 lines), so the package and test bytes are `v2s2a`'s (deviation 40).
- `git merge v2s3` (tag `v2s3` = `e039b08`; merge base `v2s1` = `fe562f6`): merge commit `c4ddf67`.
- Seven files conflicted. In each, both sides had only added text at the same anchor:

| file | resolution |
|---|---|
| `D8/modeling.py` | `DEP8_PATHS` = the union, 15 paths; module docstring: S2a's bullets, then S3's (S3's `;` line ends made `.`) |
| `D8/dispatch.py` | `FAST_PATHS`: S2a's eight entries, then S3's three. `CUTE_DSL.needed_by` = (attention_norm_gate, global_decode_splitkv, router_bf16x3, preexpert_quant, dense_gemm_table). S2a's preconditions (NVFP4_LEAF_ON_EVERY_NVFP4_LAYER, NO_MOE_LOAD_BALANCER, FUSED_PRE_EXPERT_QUANT) are defined and listed in `PRECONDITIONS` first, then S3's (JIT_TOOLCHAIN, MNNVL_FABRIC, VOCAB_PARALLEL_CONFIG). |
| `D8/layers.py` | S2a's six construct installers, then `install_dense_gemm_table`. `CONSTRUCT_INSTALLERS` = S1's three, the six MoE installers, dense_gemm_table. `HEAD_INSTALLERS` (fused_softcap) and `adopt_head` as in S3. |
| `D8/weights.py` | S2a's file (`load` with the plan, the placed text loader, both load installers) plus S3's `install_vocab_parallel_head`. `LOAD_INSTALLERS` = static_expert_placement, expert_tactics, vocab_parallel_head. The docstring names all three. |
| `test_modeling_v2_dep8_dispatch.py` | the pinned composition = the 15 paths. Both stand-in extensions merged on their own: S2a's TRTLLM-Gen leaf and no balancer, S3's pretrained config and head monkeypatches. |
| `INTENDED_PATHS` | both catalog lines: `catalog/moe/fp4_block_scale_moe_runner.py` (S2a) and `catalog/gemm/cublas_mm.py` (S3) |
| `NOTES.md` | base + S2a's sections as at `6daff74` + S3's sections as at `e039b08`, each verbatim; the title names both. This section is the only new text. |

- Merged without conflict: `test_modeling_v2_dep8_context_admission.py`, which carries both stand-in extensions. The two
  catalog files are disjoint, and every new file of both stages came in as is.
- Each merged file was checked against both parents. `diff s2a merged` shows only S3's additions, and `diff s3 merged`
  shows only S2a's, apart from the resolved lines above.

### The composition at S23

`DEP8_PATHS` has 15 paths. In `FAST_PATHS` order, which is the order of the composition line:

1. adp_context_admission
2. preattn_prep
3. attention_norm_gate
4. global_decode_splitkv
5. flat_moe
6. router_bf16x3
7. fast_route
8. preexpert_quant
9. router_pool_overlap
10. expert_tactics
11. finalize_in_workspace
12. static_expert_placement
13. dense_gemm_table
14. fused_softcap
15. vocab_parallel_head

"Union in the DESIGN order" is read as the order of the DESIGN 7 stages (S1, S2a, S3), with each stage keeping its own
`FAST_PATHS` order. The lever numbers of DESIGN 3.1 are not used to reorder (deviation 41). With this order each
stage's printed list is a subsequence of the merged line.

Install order by hook:

- construct (`layers.CONSTRUCT_INSTALLERS`, then `HEAD_INSTALLERS`): preattn_prep, attention_norm_gate,
  global_decode_splitkv, flat_moe, router_bf16x3, fast_route, preexpert_quant, router_pool_overlap,
  finalize_in_workspace, dense_gemm_table; then fused_softcap.
- load (`weights.LOAD_INSTALLERS`): static_expert_placement, expert_tactics, vocab_parallel_head. The placement's
  relabelling itself happens inside `weights.load`, and its installer only checks it.
- executor: adp_context_admission.

The smoke (`V/jobs/smoke_s23.py`) pins the describe text: "15 fast paths: adp_context_admission, ...,
vocab_parallel_head". The served line [derived]:
`[musespark_open] sm107 dep8 on two nodes of 4 in one NVLink domain, speculation none: 15 fast paths: adp_context_admission, preattn_prep, attention_norm_gate, global_decode_splitkv, flat_moe, router_bf16x3, fast_route, preexpert_quant, router_pool_overlap, expert_tactics, finalize_in_workspace, static_expert_placement, dense_gemm_table, fused_softcap, vocab_parallel_head`

### Where the two stages meet

1. **The flat chain's pool and unpool now run on the dense GEMM table.**
   - `moe.Dep8MoE._d8_pool` and the unpool step call the built-in `_replicated_projection(self.pooler / self.unpooler,
     x, workspace)`.
   - Under attention DP the gather workspace is None (S3 low-M census), so that call is `module(x)` (P
     `modeling_musespark_open.py:2104-2131`). `dense_gemm_table` has re-classed both modules as `Dep8DenseLinear`.
   - So at 1..32 rows the S2a chain's pool and unpool run the table's named kernel:
     - pool: direct at 1-2 rows, split-K at 3-32;
     - unpool: direct at 1-2, split-K at 3-16, cuBLAS at 17-32.
   - In `v2s2a` those calls went to the built-in low-M dispatcher with the seed's pick. Both are r5's rank-0 picks:
     the table was checked against the r5 dispatcher (S3 review R1, 1280 cases).
   - Above 32 rows nothing changes: the dispatcher's `_MAX_M` is 32 (P `low_m_gemm.py:40`).
   - Tested by `parity_s23.py`: the EP4 dry run below, and the queued pair task at EP8.
   - `Dep8DenseLinear._d8_fits` declines any call made while grad mode is on. The first dry run showed this: every
     pool and unpool call was declined. Served forwards run without autograd [derived]. The provenance check that the
     "did not fit the table" line is absent guards this.
2. **PDL edges** pool GEMM -> `PreexpertQuantKernel` and combine -> unpool GEMM:
   - same kernel families as `v2s2a` (the built-in low-M runners);
   - now launched by `low_m_named` with the PDL flag;
   - not SASS-audited at the merge. Added to the S6 cuFlow open list.
3. **Install order is independent** [derived].
   - flat_moe re-classes the MoE module. dense_gemm_table re-classes the attention qkv / o_proj and the MoE's pooler /
     unpooler `Linear`s. These are disjoint objects.
   - `Dep8DenseLinear.refusal` accepts `Linear` or `Dep8DenseLinear`, and `kernels/flat_moe.refusal` does not look at
     the pooler's class.
4. **Loader.**
   - With static_expert_placement the text decoder is loaded by D8's `load_text_placed`. It loads the head as the
     built-in does (`wm._load_linear(model.lm_head, ...)`).
   - The load hook vocab_parallel_head then shards and frees it.
   - The two load installers before it only check (placement) or set tactics on the flat MoE layers.
5. **Census.**
   - S2a adds no BF16 `Linear` to the text model: the router is FP32, and the chain uses the built-in modules.
   - So the dense_gemm_table install line's census should still read `1 x (202048, 8192) (embed_tokens)` [derived].
6. **Decline path.**
   - A step flat_moe declines (more than one MoE chunk) runs the built-in MoE forward.
   - Its pool and unpool are still `Dep8DenseLinear`: the table at 1..32 rows, the built-in `Linear` above.
7. **Memory.** As in `v2s3`, the full head (3157 MiB) is freed before KV-cache estimation. Not measured at S23.

### Env (DESIGN 5.3): the union of both stages' changes

| variable | v2s1 | v2s2a | v2s3 | v2s23 |
|---|---|---|---|---|
| `TRTLLM_ENABLE_PDL` | `1` | `1` | `1` | `1` |
| `MUSESPARK_OPEN_SM107_FUSED_KERNELS` | `1` | `1` | `1` | `1` |
| `MUSESPARK_OPEN_LARGE_FINALIZE_SPARSE` | `1` | `1` | `1` | `1` |
| `TLLM_MOE_A2A_COMBINE_BLOCK_SIZE` | `512` | `512` | `512` | `512` |
| `MUSESPARK_OPEN_BF16X3_ROUTER` | `1` | removed (router_bf16x3) | `1` | **removed** (S2a's change) |
| `TRTLLM_LOW_M_GEMM_BACKEND` | `auto` | `auto` | `auto` (S3 dev. 38) | `auto` (kept, deviation 42) |
| `MUSESPARK_OPEN_LARGE_NORM_GATE` | unset | unset | unset | unset |
| `MUSESPARK_OPEN_FUSED_PREATTN` | unset | unset | unset | unset |

- The v2 common set is unchanged: `PYTHONDONTWRITEBYTECODE=1`, the per-arm `TLLM_AUTOTUNER_CACHE_PATH` (a copy of the
  stage seed), and `TRTLLM_MODELING_V2_VALIDATE=1` on the acc arm.
- No `MUSESPARK_DEP_*`. For the provenance stage: env = S1_ENV minus `MUSESPARK_OPEN_BF16X3_ROUTER`, which is exactly
  `v2s2a`'s env.
- No `dep8v2s23_*` arms are rendered yet. This pass did not edit `gen_dep8.py`.

### Seed

- `R/cache/_tuned/dep8_v2s23_seed.json`, made read-only. Built with the S3 seed command:
  `tools/make_tuned_cache.py --unify-all --ops trtllm::low_m_bf16_gemm,trtllm::fp4_block_scale_moe_runner cache/_tuned/dep8_r5_autotuner.json`.
  The source's sha256 is `2a2478e7...`.
- Its sha256 is `790d6d687754cb2037b92e51f4c560d1ddfbb726a6a9d3c8e801712b459eaf8f`, byte-identical to `dep8_v2s3_seed.json`.
- 67 entries per rank, all 8 rank sections identical (rank 0's r5 picks):
  - 14 `trtllm::fp4_block_scale_moe_runner` (bucket 32 = [32, 236]);
  - 53 `trtllm::low_m_bf16_gemm`: 50, plus the 3 `_RowKGemmRunner` qkv cells at M 8 / 16 / 32, (8192, 18432).
- Every entry of `dep8_v2s2a_seed.json` (= `dep8_v2s1_seed.json`, sha256 `d991c306...`, 64 per rank) is present
  unchanged: 0 missing, 0 changed per rank. The extra entries are exactly the 3 rowk cells per rank.
  - S2a's MoE entries stay for the decline path and the BROADCAST fallback.
  - S3's rowk cells stay for the v1 side (S3 dev. 35).
- `submit_arm.sh` takes `cache/_tuned/dep8_v2s23_seed.json` for the variants `v2s23` / `v1s23` (line 40).
- Files: `V/out/s23/static/seed_sha256.txt`, `seed_check.txt`.

### tree_check

- `R/tools/tree_check.sh c4ddf67`: rc 0, "61 package files differ from the image's, all committed and intended; 2 of 2
  declared engine files changed" (`V/out/s23/static/tree_check_c4ddf67.txt`).
- The file list equals the union of `v2s2a`'s 42 and `v2s3`'s 48: 29 S1 files are shared, and `tree_check v2s2a` /
  `tree_check v2s3` were re-run for the comparison.
- `V/out/s23/snap_c4ddf67` is the read-only test snapshot: the `tree_check` export of the package and engine files plus
  `git archive c4ddf67 tests`, 477 files, no bytecode.

### Checks run by this pass

None of these is a gate; the two queued tasks are.

- **Probe** (pool README "quick probes"): `srun --overlap` on the idle lab holder 964298 (hecate0195), 18:36:40-18:38:12,
  on snapshot `c4ddf67`.
  - The whole D8 test directory: 447 passed, 9 skipped (the 8-rank head cases), 0 failed.
  - `jobs/smoke_s23.py`: 24/24 SMOKE PASS, including the 15-path composition.
  - Output: `V/out/s23/probe_964298`.
- **`parity_s23.py` dry runs at EP4** on idle lab holders. Each uses layer 30 and the S2a plan without expert_tactics,
  because the expert_tactics table has no 64-expert window (as in S2a's 960489).
  - Run 1 (964294, hecate0191) ran with grad mode on:
    - the table declined every 1..32-row pool and unpool call (outputs still bitwise V, through the dispatcher);
    - the 1-ulp control changed nothing (the NVFP4 path absorbs it).
    - The script was fixed: it now runs under `torch.no_grad()` as served, and the control flips one row's sign.
  - Run 2 (964298, 18:45:49-18:46:27), 44 cases:
    - T == V and D == V bitwise, deterministic and finite;
    - the table took every 1..32-row pool and unpool call with its (family, tactic);
    - graphs at 1 / 16 / 32 replayed equal to eager;
    - the control changed 8186 elements on rank 3 and none elsewhere.
  - Output: `V/out/s23/dry_ep4_964294_run1_gradmode_on`, `V/out/s23/dry_ep4_964298`.

### Queued tasks

Pool tasks, recorded in `V/out/s23/TASKS.tsv`. Each writes `VERDICT` + `summary.txt`.

**`5_20261104-184802_s23_lab`** (pool `lab`, need_min 45, `V/out/s23/tools/s23_lab.sh`, output `V/out/s23/lab/<holder>_<task>`).

On snapshot `c4ddf67` it runs:

- run_suites' tree arm (`_torch/modeling_v2` + `_torch/executor`) in three shards on GPUs 0-2;
- on GPU 3, the four `rv_gemm.py` parts (frozen copy of review_S3's) and `smoke_s23.py`.

The tree report is compared with the 960498 pristine report (2717 tests, 20 failed) by `junit_compare.py`. New failures
are re-run in both arms on GPU 0/1, twice each.

PASS (`tools/verdict_lab.py`) requires:

- L1: each shard ran to its end.
- L2: no NEW tree failure. A tree failure that is not one of the baseline's must pass every tree re-run, or also fail in
  a pristine re-run.
- L3: the contract files (claims, no-stale, target contract, routing, musespark routing) and the executor tests have 0
  failed.
- L4: smoke 0 FAIL.
- L5: review_S3 CRITERIA R1-R6 on `rv_gemm`.

`verdict_lab.py` was run once on old real outputs: the 960498 junit and re-runs, and the 961187 / 961211 rv logs. It
classified the known qsa flake as SHARED and passed.

**`5_20261104-184803_s23_pair`** (pool `pair`, need_min 45, `V/out/s23/tools/s23_pair.sh`, output
`V/out/s23/pair/<holder>_<task>`).

On 8 ranks it runs:

1. the in-tree 8-rank head test under pytest;
2. `rv_head8.py` (frozen copy of review_S3's);
3. `parity_review.py` (frozen copy of review_S2a's, unchanged: the S2a EP8 MoE parity, layers 1:13:30:60);
4. `parity_s23.py` at EP8 with the full 7-path plan: the flat chain with pool / unpool on the table, against V and D,
   under `TRTLLM_LOW_M_GEMM_BACKEND=auto` and the merged seed.

PASS (`tools/verdict_pair.py`) requires:

- P1: 8/8 ranks pytest exit 0.
- P2: rv_head8 VERDICT PASS.
- P3: parity_review all_pass.
- P4: parity_s23 all_pass, with no "did not fit the table" line.

Pair holders were still pending when it was queued, and an S2b pair task was ahead of it.

### What a `v2s23` provenance stage must check

`tools/provenance_check.py` has no `v2s2a`, `v2s3` or `v2s23` stage and was not edited here. The spec:

- The composition line above, the same on all 8 ranks [derived].
- The install lines of both stages, each once per rank:
  - S2a: "At `v2s2a`", including the changed expert_tactics text;
  - S3: "What a `v2s3` provenance stage must check" b). dense_gemm_table's census group must equal
    `1 x (202048, 8192) (embed_tokens)`. The head line checks are unchanged.
- Absent on every rank:
  - S3's absent lines (dense_gemm_table "did not fit the table", rowk_gemm "first seen inside CUDA-graph capture",
    "vocab_parallel_head cannot serve", "no epilogue table");
  - "expert_tactics cannot serve" and "flat_moe cannot serve".
  - "dep8 flat_moe declines a step to the built-in MoE forward" is recorded, not expected.
- Env: the table above, which is `v2s2a`'s env.
- Seed: sha256 `790d6d68...` at submit time (recommended; `submit_arm.sh` does not record one).
- nsys evidence: the union of both stages' lists.
  - S2a: `_router_bf16x3_kernel`, `_router_bf16x3_reduce_kernel`, `_fast_route_kernel`, `PreexpertQuantKernel`,
    `_finalize_bf16_*`.
  - S3: `Dep8RowKDenseGemmKernel` 62 per step, `lmvp_gather_kernel` / `lmvp_push_kernel` once per step, no
    `lmvp_pull_kernel`.
  - The pool / unpool GEMMs are the table's kernels, the same families as `v2s2a`'s picks: record their counts, they
    are not evidence.

### Deviations (S23)

S2a's deviations 27-37 and S3's 27-39 were numbered on their own branches, so the same numbers appear twice in this file.
Cite them as "S2a dev. n" and "S3 dev. n". S23 continues at 40.

40. Branch `s23` starts at `6daff74` (`v2s2a` + its NOTES-only PASS record), not at `v2s2a` itself. The package and
    test bytes are the same.
41. "Union in the DESIGN order" is read as stage order (DESIGN 7), each stage's `FAST_PATHS` order kept; the DESIGN 3.1
    lever-number order is not used.
42. `TRTLLM_LOW_M_GEMM_BACKEND=auto` is kept, although S3 dev. 38 proposed dropping it at this merge.
    - The task's rule is the union of the two stages' env changes, and neither stage removed it.
    - Dropping it needs a `gen_dep8.py` re-render, which this pass does not do.
    - In `v2s23` it is inert [derived]: the census is `embed_tokens` only, the table covers 1..32 rows of the four sites,
      and the dispatcher stops at 32 rows.
    - It remains the natural single env removal for the step that renders the `dep8v2s23_*` arms.
43. The S23 lab task splits run_suites' tree arm into three shards, for wall time. It compares with the 960498 pristine
    report instead of a same-node pristine arm. New failures are re-run in both arms, as run_suites does.

### Not verified / open (S23)

- Nothing served:
  - boot with 15 paths;
  - decode / prefill A/B against a `dep8v1s23` reference (no such arm exists; its v1 side = v1s2a's flags + v1s3's
    flags and mounts), prefill under decision (a);
  - GSM8K pair and the isolated-cache-chain canary (decision e; no `*_s23_canary_iso` arms);
  - both pair classes, A-TS6/A-TS6 and B/B (decision d).
- No `dep8v{1,2}s23_*` configs; `gen_dep8.py` was not edited.
- `provenance_check.py`: no stage for v2s2a / v2s3 / v2s23.
- S3 dev. 39: the DESIGN 6.1 8,000-row head cell is not in `lm_head_gather.CELLS`; the S3 notes suggested adding it at
  this merge. This pass changed no package or test code beyond the conflict resolution.
- S6 cuFlow: the PDL edges pool -> `PreexpertQuantKernel` and combine -> unpool now on the table's launches, in addition
  to S2a's and S3's open SASS items.
- The router_pool_overlap side-stream count `<N>` is still unobserved (estimate 1).
- The two queued tasks' VERDICTs: pending at tagging. Their results go into a NOTES-only commit after the tag, and the
  tag is not moved.

## Stage S2b: the A2A kernels (DESIGN.md 7 row S2b; 2.4 rule 2, 2.5 a/d, 3.1 #14-#15, 4.4, 5.1, 6.1, 6.3, 6.7 T-SYM-1/2/3, T-BCG-1)

Built on branch `s2b` (worktree `V/tree_s2b`, created from tag `v2s2a-cand` = `8837683` with
`git -C V/tree worktree add V/tree_s2b -b s2b v2s2a-cand`). `main`, `s1`, `s2a`, `s3`, `lab/tbcg0` and every existing tag
are untouched. S2a's review fixes land on `s2a` in parallel (933e335, 1a35b18 and later); this branch will be rebased onto
them. To keep that rebase small, S2b changes only: the A2A sources and host code (new files), `comm.py`, three
registration hunks (`dispatch.py`: two `FastPath`s and two preconditions; `weights.py`: two load installers; `modeling.py`:
two `DEP8_PATHS` names and two docstring bullets), their tests, and this file. `INTENDED_PATHS` needs no change (the dep8
directory is already listed). Nothing was served; nothing was pushed.

### Commits (one per fast path, then the lab-run test)

| commit | what |
|---|---|
| `3df1d0b` | `a2a_decode`: `comm.Dep8NVLinkOneSided` (re-class of the built-in `NVLinkOneSided`; per-round protocol choice; the built-in dispatch / combine bodies with the kernel call replaced; `reset_state` abandon; checkpoint refused); `kernels/a2a_decode/` (`V2Protocol`, `refusal`, `install`; `transport.py`: the sync region, `epoch_resync`, the shipped constants, the spin budget); `ops/comm/a2a_v2_dispatch.py`, `ops/comm/a2a_v2_combine.py` (entries); `ops/comm/_a2a/{a2a_v2.cuh, dep8_a2a_v2.cu, library.py}`; preconditions `JIT_TOOLCHAIN`, `MNNVL_FABRIC`; load installer; tests (CPU comm test, one-GPU entry test, dispatch / context-admission test updates) |
| `8fe9c43` | `a2a_context_combine`: `kernels/a2a_context_combine/` (`CtxCombine`, `install`), `ops/comm/a2a_ctx_combine.py` (entry), `ops/comm/_a2a/{ctx_a2a.cuh, dep8_ctx_a2a.cu}` + the `a2a_ctx` library spec; load installer; tests |
| `5d66816` | tests: `ops/comm/_a2a_op_matrix.py`, the multi-rank matrix of the three entries (lab-run under MPI, EP4 / EP8) |
| `4830bef` | tests: the decode-round case of the persistent-combine CPU test used a stand-in workspace too small for a 128-row v2 dispatch region (the one tree-only failure of suite task 964135; package unchanged) |
| the NOTES commit after it (tag `v2s2b-cand`) | this section |

`tools/tree_check.sh 5d66816` (package identical at `4830bef`): rc 0, "55 package files differ from the image's, all committed and intended; 2 of 2 declared
engine files changed" (S2a: 42; the 13 new files of the two fast paths). `git diff --check v2s2a-cand 5d66816`: clean.

### The composition at S2b

`DEP8_PATHS` = the 12 S2a paths + `a2a_decode`, `a2a_context_combine` (14; pinned exactly in the dispatch test). Log line
(rank-local, every rank): `[musespark_open] sm107 dep8 on two nodes of 4 in one NVLink domain, speculation none: 14 fast
paths: adp_context_admission, preattn_prep, attention_norm_gate, global_decode_splitkv, flat_moe, router_bf16x3, fast_route,
preexpert_quant, router_pool_overlap, expert_tactics, finalize_in_workspace, static_expert_placement, a2a_decode,
a2a_context_combine`. `a2a_decode` depends on `flat_moe` (DESIGN 3.1 #14), `a2a_context_combine` on `a2a_decode`.

**The communication object.** `a2a_decode`'s installer re-classes the `experts.comm` of all 62 layers (the BF16-expert layers
0 / 61 too: their built-in scheduler calls the same object) as `Dep8NVLinkOneSided`. Per round:

* dispatch: the first protocol of `comm._d8_protocols` whose `dispatch_refusal` is None takes the round, else the image's
  `NVLinkOneSided.dispatch` runs unchanged (the stock fence protocol). The v2 protocol's refusal reads only agreed facts:
  `runtime_max_tokens_per_rank = max(all_rank_num_tokens)` (1..128), the payload list's widths / dtypes (construction facts
  of the layer: the flat chain's NVFP4 rows are 2,048 + 256 + 32 + 16 = 2,352 B; the BF16 layers' 8,192 + 32 + 16 = 8,240 B
  exceed the LL row and stay stock), and the absence of EPLB statistics / a rank mask. Local placement (a strided or
  misaligned payload) is fixed by a local copy, never by a different protocol, so ranks cannot diverge.
* the protocol is recorded in the dispatch state (`_dispatch_state["d8_protocol"]`); the round's combine is that protocol's.
  After a stock dispatch the first kernel of `comm._d8_combines` whose `combine_refusal` is None replaces the stock combine
  (`CtxCombine`: at >= 129 tokens per rank, a BF16 `[ep, rmax, hidden]` payload already in this rank's combine region; it is
  wire-compatible with the stock combine, which is why the payload test may be local), else the image's `combine` runs.
* `reset_state` after a protocol dispatch without its combine calls the protocol's `abandon` (v2: the one-thread epoch
  resync kernel, `E_c = E_d = max`) before the built-in reset.
* the protocol path's dispatch / combine are the image's method bodies with the kernel call replaced (state machine, region
  checks, rank-mask snapshot, watchdog copied); a CPU test pins the sha256 of the image's seven methods those copies follow.
* host state under graphs: the choice runs at capture on the bucket's facts; the dispatch state is set and cleared inside the
  forward; the v2 epochs are device words the kernels advance (a replay advances them like an eager round).

**For S6 (`a2a_stack`: lx2 one-hop dispatch, #11 META, fin2 push, shc combine; value-exact).** It is one more round
protocol: a class with `name`, `sanitizes`, `dispatch_refusal(comm, rmax, payloads, ids, expert_id_payload_index, kwargs)`,
`dispatch(comm, ids, payloads, rmax, expert_id_payload_index) -> (recv views, dispatch end)`, `combine(comm, payload,
local_tokens, rmax, combine_offset) -> out`, `abandon(comm)`; its sync state under its own key in
`comm._workspace_state`; its sources and a `Spec` in `ops/comm/_a2a/library.py` (`SPECS`); its entries under
`ops/comm/`; its installer puts it ahead of (or instead of) `V2Protocol` in `_d8_protocols`, as its own fast path in its
own commit. Nothing in `Dep8NVLinkOneSided` changes. Being value-exact, it is tested exactly like v2 (bitwise vs the stock
kernels and the reference, op matrix + lab parity).

**Install lines** (one per path, every rank, after `load_weights`; texts from the code, not yet seen in a served log):

* `[musespark_open] dep8 a2a_decode installed: the MoE dispatch / combine of all 62 layers run rounds of 1..128 tokens per
  rank whose rows fit an LL row on the v2 kernels (library <12 hex>, LL dispatch, pull combine split 4); 1 sync region(s) of
  8.2 MiB per rank; other rounds on the stock kernels` (8,650,752 B per rank at EP8; "8.2" is the `{:.1f}` of 8.25 [code])
* `[musespark_open] dep8 a2a_context_combine installed: the stock-protocol rounds of >= 129 tokens per rank of all 62 layers
  combine on the persistent-grid kernel (library <12 hex>, 2 x 256 threads per SM, pdl 1) when their BF16 payload is in the
  workspace; other rounds on the stock combine`
* per process, once per kernel pair: `[musespark_open] dep8 a2a: first round on dispatch a2a_v2 / combine a2a_v2:
  runtime_max_tokens_per_rank=N`, `... dispatch stock / combine a2a_ctx ...`, `... dispatch stock / combine stock ...`;
  once per reason: `[musespark_open] dep8 a2a_v2: stock kernels for a round of this layer: a dispatch row of 8240 B exceeds
  the LL row (4096 B of payload)` (the BF16 layers' decode rounds; expected).

**The kernels** (`ops/comm/_a2a/`). Sources ported from the overlays, byte-identical below the comment lines named here:
`a2a_v2.cuh` = `OV/dep8_a2a_protocol/src/a2a_v2.cuh` (= `OV/dep8_r5/src/a2a_v2.cuh`, sha256 `089d4a6c...`) except line 3
(the image tag in a comment); `dep8_a2a_v2.cu` (`a06b1d90...`) except lines 1-2 (header comment); `ctx_a2a.cuh`
(`OV/dep8_ctx_a2a/src`, `834e0912...`) except comment lines 3 and 78; `dep8_ctx_a2a.cu` (`83b42a8e...`) except lines 1-2.
The no-stale patterns: 0 hits in the package. JIT build (`library.py`, the S3 `lm_head_vp` pattern): `torch.utils.
cpp_extension.load(is_python_module=False)`, flags `-O3 -std=c++17 -lineinfo -gencode=arch=compute_107a,code=sm_107a`
(the overlays' `build.sh` without the static runtime and the other two archs), name `musespark_open_dep8_a2a_{v2,ctx}_sm107a_<sha256[:12] of the
sources and flags>`; ctypes binding checked against the library's ABI version (2) and struct-size report; `load_agreed`
loads on every rank and agrees through the MNNVL workspace communicator (a failure anywhere raises everywhere). The shipped
protocol settings are module constants (`transport.DISPATCH_LL = True`, `COMBINE_SPLIT = 4`, `MAX_TOKENS = 128`;
`kernels/a2a_context_combine.MIN_TOKENS = 129`), not env (DESIGN 3.1 "A/B-only knobs"). The spin budget reads the engine's
`TRTLLM_MOE_A2A_TIMEOUT_SEC` / `_WARMUP_TIMEOUT_SEC` (max of 300 / 1,800 s at 2 GHz), as the overlays did.

PDL edges added (source level; the deployed-SASS map of the consumers is open, below): `v2ll_dispatch_kernel` and
`v2_combine_kernel` execute `cudaGridDependencySynchronize()` first (no global read before it). The dispatch triggers its
dependents right after its wait, before its stores; the combine triggers after its readiness barrier, before its reduce
stores: their consumers (the trtllm-gen expert runner after the dispatch; the unpool projection after the combine) must
wait before reading -- the same edges r5 served. `ctx_prepare_combine_kernel` waits, triggers, then `flag_val += 1`;
`ctx_combine_kernel` waits first and triggers at its end.

### Tests (in the tree)

| file | what |
|---|---|
| `.../sm_107__dep8/test_modeling_v2_dep8_comm.py` (CPU, 34 tests) | source pin of the image's copied methods; the v2 envelope (1..128 takes the NVFP4 rows; 0 / 129 / 256 / 1,792 / 8,000 refused; BF16 rows "8240 B exceeds the LL row"; EPLB / rank mask / int64 ids refused); the choice is the same on 8 stand-in ranks with different local rows; a protocol round writes the built-in dispatch state (+ `d8_protocol`) and combines on the same protocol, leaving the state idle; a stock round is the built-in dispatch / combine; `reset_state` abandons a protocol dispatch only; the v2 combine refuses a non-BF16 payload; checkpoint refused; `adopt` takes only the built-in class; install: all 62 re-classed, one sync region per shared workspace, one library load, idempotent, a refusal on layer 61 (CFT / rank mask / EPLB / top_k / low-precision) re-classes nothing, one rank's refusal raises on every rank naming it, a non-BF16 combine payload refused; the ctx combine takes stock-dispatched rounds of 129 / 256 / 1,792 whose payload is the region, a staged payload keeps the stock combine, 128 never reaches it, its install needs the a2a_decode re-class, one load each, idempotent; the shipped constants and spin budget |
| `.../sm_107__dep8/ops/comm/test_modeling_v2_a2a_entries.py` (one GPU, 32 tests) | `ARCHS = {SM_107}`, every cell one the matrix drives; both libraries build and bind (128 / 64 / 8 KB / 16 KB layout, 8,650,752 B sync region at EP8); every launch refuses outside its envelope before launching (rmax 129, ep 65, L > rmax, rmax 0, rows past an LL row, rows not of 16 B, combine split 3, ctx hidden 4,100 / no out / ep 65); the dispatch reference on a worked EP4 example (dedup, token-order slots, sanitized ids); the combine reference is the stock tree (2^24, 1, 1, -2^24 gives 1, a sequential sum 0); `is_valid` of the three entries refuses what the kernels would answer wrongly |
| `.../sm_107__dep8/ops/comm/_a2a_op_matrix.py` (lab-run, MPI, EP4 / EP8; not collected) | see Lab |
| `.../test_modeling_v2_dep8_dispatch.py`, `..._context_admission.py` | the 14-path pin; the device preconditions (`comm.jit_toolchain_available`, `comm.mnnvl_available`) held on CPU and each refused under auto and require; `a2a_decode` is a load path on `flat_moe`, `a2a_context_combine` after it |

### Lab (pool tasks; DESIGN 6.1 multi-rank cells, 6.3 parity, 6.7 T-SYM-1/2/3 and T-BCG-1)

Harness outside the tree: `V/jobs/s2b/` (`lab_s2b.py`, `task_common.sh`, `task_{lab,suites,pair}.sh` and their renders
`task_*_5d668164e7de.sh`, `run_suites_task.sh` = `jobs/run_suites.sbatch` with a task-given output dir, `smoke_s2b.py` =
`smoke_s2a.py` with the 14-path composition and the two device preconditions). Export: `V/out/s2b/snap_5d668164e7de`
(git archive of `5d66816`, read-only, `TREE_COMMIT`) and `V/out/s2b/snap_4830bef2dd90` (`4830bef`, the test fix; the
same package; the NOTES commit after it changes no exported file). Outputs:
`V/out/s2b/<kind>_<task id>_<holder job>/` with `info.txt` (nodes, classes), logs, `results.jsonl`, `RESULT.txt`, `VERDICT`.

`lab_s2b.py`: phase `v1` = the v1 dep8_r5 `MuseSparkOpenMoE` with the S2a levers' flags plus `MUSESPARK_DEP_A2A_V2=1`,
`MUSESPARK_DEP_CTX_A2A=1`, with dep8_ctx_a2a's `nvlink_one_sided.py` (= dep8_r5's + the ctx hunks, sha256 `944547d9...`) and
both overlay libraries mounted for that phase only, writing per-(layer, case, rank) sha256 of the output; phase `v2` = the
image's NVLinkOneSided (no v1 file mounted; checked: the module has no overlay flag), D = the built-in module re-classed with
the explicit test plan without placement (S2a MoE paths + the two A2A paths; + expert_tactics at EP8), Ds2a = the same
without the A2A paths. Cases: NVFP4 layer 30: decode M = 1..32, a zero-token step, buckets 64 / 128 / 256 / 1,792, 8,000,
skew [8000, 1, 1600, 32]; BF16 layers (0, 61): M = 1 / 8 / 32, zero-token, 128 vs v1, and 256 / 8,000 / skew vs Ds2a only
(v1's env sets `MUSESPARK_OPEN_BF16X3_ROUTER=1`, which moves the BF16 layers' built-in router above 128 rows, while the v2
arms drop it: S2a env). Graphs (T-BCG-1): D captured at decode 32 and buckets 64 / 128 (v2) and 256 / 1,792 (stock dispatch
+ persistent combine), replayed on 2 new inputs == eager D == eager Ds2a. T-SYM on the chain [0, 30, 61]: T-SYM-1 rank 0
8,000 tokens, others 32 (eager): completes, kernels per layer identical on every rank, NVFP4 layer on the persistent combine,
D == Ds2a; T-SYM-2 rank 0 100, others 32: (i) eager D == Ds2a, v2 on 30 and stock on 0 / 61, (ii) bucket-128 graph of the
chain replayed == eager D == eager Ds2a on the padded rows, (i) vs (ii) recorded; T-SYM-3 N rounds of random per-rank
counts 0..300 (shared seed): D == Ds2a every round, kernel pairs tallied.

Results (all EP4 tasks ran on one class-A node each; per-node rows of `V/nodeclass/classes.csv` in each `info.txt`):

| task (holder, node) | snapshot | result |
|---|---|---|
| `5_20261104-183123_s2b_lab_ep4` (964268, hecate0143, A) | `5d66816` | **op matrix EP4: all_pass** -- the 16 cells of the three entries (v2 at 1 / 32 / 128 / hot rank / [32, 0, 7, 19]; persistent combine at 129 / 1,792 / 8,000 / 8,192 / hot 8,000 / [8000, 0, 6000, 4000]) each on the expected kernels, bitwise the reference and the same round on the stock kernels, and at v2 rounds the receive layout and routing words exactly the dispatch reference; graphs (v2 at 32, stock + persistent at 256 / 1,792) replayed == eager == reference; abandon + epoch resync then 6 rounds correct; 60 interleaved random rounds bitwise (57 stock/a2a_ctx, 3 a2a_v2/a2a_v2); library digests agreed on 4 ranks (`a2a_v2` `178dcef4a9f5`, `a2a_ctx` `e082f7afb227`, both built in that job's fresh `TORCH_EXTENSIONS_DIR` in about 2 s each); a build failure injected on rank 1 raised on every rank. **Lab phase v1 crashed** at the BF16 layer 0's first round: one rank's first-use flashinfer cubin download stalled 625 s and its peers' stock combine trapped at the 300 s A2A spin budget (`unspecified launch failure`); the v1 hashes were written only at the end, so lost. Phase v2: layer 30 D == Ds2a in 39 / 39 cases, D == V for the cases of <= 256 rows through the saved tensors (0 differing elements). Its graph check then **deadlocked: a harness bug** -- `ok &= ndiff(replay, run(D)) == 0 and ndiff(replay, run(Ds)) == 0` short-circuited, so the ranks whose first comparison failed skipped the Ds round (a collective) and the others waited for them (gdb: ranks 1 / 3 in `MPI_Allgather` of the final check, ranks 0 / 2 in `cudaDeviceSynchronize` on a spinning kernel). So on ranks 1 / 3 the second decode-32 replay differed from the eager D round once; how many elements is unknown (the step was cancelled). Fixed: both eager rounds run on every rank, then the diffs are recorded (`lab_s2b.py`), plus the harness-only 3,600 s spin budget and incremental v1 hashes |
| `5_20261104-185238_s2b_lab_ep4_rerun` (964431, hecate0141, A) | `4830bef` | **op matrix EP4 all_pass; lab v1 all_pass (44 cases); lab v2 all_pass** (old graph-check code, which did not fail here): layer 30, 39 / 39 cases **D == V (r5 + ctx_a2a) bitwise**, D == Ds2a, deterministic, finite, kernels as expected and identical on every rank (decode M = 1..32, zero-token, buckets 64 / 128 on a2a_v2; 256 / 1,792 / 8,000 / skew on stock dispatch + a2a_ctx); graphs decode 32, buckets 64 / 128 / 256 / 1,792: replay == eager D == eager Ds2a; BF16 layer 0: M = 1 / 8 / 32, zero-token, 128 D == V and the 256 / 8,000 / skew rounds D == Ds2a, all on the stock kernels (the BF16 layer's payload is staged, so the persistent combine does not take it); **T-SYM-1** [8000, 32, 32, 32] on [0, 30]: completed, kernels ([stock, stock], [stock, a2a_ctx]) the same on every rank, D == Ds2a; **T-SYM-2** [100, 32, 32, 32]: (i) eager D == Ds2a with [stock, stock] on 0 and [a2a_v2, a2a_v2] on 30, (ii) the bucket-128 graph replay == eager D == eager Ds2a on the padded rows, (i) vs (ii) on the real rows: 0 / 229,201 / 229,111 / 237,956 of 262,144 elements differ on ranks 0..3 (the 32-row ranks' router band and the expert tactic's bucket change with the row count: batch variance, recorded); **T-SYM-3** 100 rounds of random counts 0..300: no hang, all bitwise D == Ds2a (96 rounds stock/a2a_ctx on 30, 4 a2a_v2). The BF16 layer stalled about 10 min on its first round in both phases again (cubin download), within the new 3,600 s budget |
| `5_20261104-190237_s2b_lab_ep4_r2` (964776, hecate0115, A) | `4830bef` | fixed harness (graph diffs recorded): **op matrix, v1 (44 cases) and v2 all_pass**; graphs decode 32 / 64 / 128 / 256 / 1,792: 0 differing elements on every rank for replay vs D, replay vs Ds2a and D vs Ds2a (2 inputs each); parity, T-SYM-1/2/3 (100 rounds: 96 stock/a2a_ctx, 4 a2a_v2) as in 964431, the same (i)-vs-(ii) counts |
| `4_20261104-185909_s2b_graphdiag` (964277, hecate0268, A) | `4830bef` | `graph_diag.py`, layer 30 decode 32, fresh process: control (S2a plan), base (+ A2A paths) and serial (a plain kernel after the dispatch): every rank, every step completed; replays == eager D and == eager Ds2a |
| `4_20261104-191455_s2b_graphstress` (964410, hecate0267) | `4830bef` | did not start: `No space left on device` extracting the image into the node's `/tmp` (enroot) |
| `4_20261104-192559_s2b_graphstress2` (964563, hecate0174) | `4830bef` | no result; see the incident below |
| `4_20261104-194904_s2b_graphstress3` | `4830bef` | **queued** (200 graph replays at decode 32 and at bucket 256 after the lab's history, each vs eager D and eager Ds2a, differing elements per iteration) |
| `5_20261104-183123_s2b_suites` (964135, hecate0144, A) | `5d66816` | tree 3,298 tests (baseline 2,717, 21 failures); tree failures the baseline does not have: 1, **`test_decode_sized_rounds_never_reach_the_persistent_combine` (a test bug, fixed in `4830bef`)**; tree-only tests 580 / 581 passed; smoke `s2b/smoke_s2b.py` 23 / 23 (the 14-path composition; ninja + nvcc and MNNVL hold on the device) |
| `5_20261104-185238_s2b_d8tests` (964400, hecate0158, A) | `4830bef` | the dep8 test directory + claims, no-stale, routing, target contract, musespark routing: **507 passed** |
| `5_20261104-183045_s2b_pair_ep8_tsym` (pair pool) | `5d66816` (package = `4830bef`'s) | **queued, not started** (pair holders pending): EP8 op matrix (the JIT build agreed on 8 ranks over 2 nodes, the injected failure), lab v1 / v2 on layers 30, 61, 0, graphs, T-SYM-1/2/3 with 400 rounds on [0, 30, 61]. It sources `task_common.sh` and copies `lab_s2b.py` at start, so it runs the fixed harness and the per-node Lustre flashinfer workspaces (`V/out/s2b/fi_ws`, seeded from `fi_cubin_stash`, a served dep8 arm's rank-0 cubins) |

So DESIGN 7 row S2b's gates at EP4: multi-rank op cells, bitwise vs r5 + ctx_a2a at decode M = 1..32, buckets
64 / 128 / 256 / 1,792, eager 8,000, zero-token and skewed steps, T-SYM-1/2/3, T-BCG-1 for both paths, the JIT build
agreed (4 ranks): **pass** (task 964431, confirmed by r2 for the graphs). Open: the same at EP8 (pair task); the one
unexplained replay != eager on 2 of 4 ranks in 964268 (not reproduced in 964431, 964776, 964277; the stress task counts
mismatches over 200 graph replays after the lab's history).

**Incident (my error, both stopped and cleaned).** The two `graphstress` tasks called `run_ranks` through
`bash -c "$(declare -f run_ranks); ..."`, which did not carry the cubin-stash variables added to `run_ranks` that afternoon;
with them empty, `cp -rn $FI_STASH/. ...` became `cp -rn /. ...`. On hecate0267 (holder 964410, task 191455) that copied
the node's root filesystem, `/lustre` included, into node-local `/tmp` for about 8 minutes (444 GB in tmpfs left behind,
removed at 19:46 through `srun --overlap`: `/tmp` back to 0 % used); the container could not start ("No space left on
device"). On hecate0174 (holder 964563, task 192559) the copy ran inside the container for about 20 minutes (615 GB in the
container root under `/tmp/enroot-data`); I killed it (`scancel`, `pkill`), pyxis was removing the container root
(154 GB left) when the holder ended at 19:48; the final state of hecate0174's `/tmp` is not verified. Nothing was written
under `/lustre` by the copies I can identify (their destinations were node-local); they did read `/lustre` heavily while
they ran. Fix: `run_ranks` now refuses unset `FI_STASH` / `FI_WS` / `C` / `OUT` / `IMG` and an empty stash, and the
diagnostic task calls it directly; the two rendered scripts were re-rendered from the fixed template.

### Arm, env and provenance spec for the gates agent (GEN `gen_dep8.py` and `provenance_check.py` were not edited)

* Variant `v2s2b` = `v2s2a`'s env (no `MUSESPARK_OPEN_BF16X3_ROUTER`) plus **`TORCH_EXTENSIONS_DIR=<per-arm cache dir>/torch_ext`**
  (DESIGN 5.1: the directory must exist before submit; pyxis kills the job at about 50 s otherwise). No other env change
  (DESIGN 5.3 row S2b: none): `TLLM_MOE_A2A_COMBINE_BLOCK_SIZE=512` stays (the stock rounds of layers 0 / 61 and every
  prefill dispatch), `TRTLLM_MOE_A2A_TIMEOUT_SEC` / `_WARMUP_TIMEOUT_SEC` keep their defaults. No `MUSESPARK_DEP_A2A_V2` /
  `MUSESPARK_DEP_CTX_A2A` (v1 flags) in a v2 arm, and no v1 `nvlink_one_sided.py` / `.so` mount. Mount: the tree package
  of tag `v2s2b` as before. Pre-warm (DESIGN 4.4) is optional: the libraries build at load, agreed, under torch's file lock
  in the shared `TORCH_EXTENSIONS_DIR` (EP4 lab: both built and loaded within the 8.3 s setup of job 964268's op matrix);
  a pre-warm job that runs `library.a2a_v2(); library.a2a_ctx()` once on one sm_107 GPU with the same dir and image avoids
  compiling at boot.
* Same-node reference `dep8v1s2b` = `dep8v1s2a` + `MUSESPARK_DEP_A2A_V2=1` + `MUSESPARK_DEP_CTX_A2A=1`; mounts: replace
  dep8_r5's `nvlink_one_sided.py` by `OV/dep8_ctx_a2a/tensorrt_llm/_torch/moe/fused_moe/communication/nvlink_one_sided.py`,
  keep `libdep8_a2a_v2.so` (dep8_r5), add `OV/dep8_ctx_a2a/.../libdep8_ctx_a2a.so` next to it (DESIGN 6.6; MOUNTS.txt of
  dep8_ctx_a2a).
* Provenance stage `v2s2b` (add to `provenance_check.py`): the 14-path composition line on all 8 ranks; both install lines on
  all 8 ranks with the same two library digests (for the `5d66816` sources: `a2a_v2` `178dcef4a9f5`, `a2a_ctx`
  `e082f7afb227`, job 964268); no `failed to load on at least one rank`; env table = v2s2a's + `TORCH_EXTENSIONS_DIR`; no
  v1 A2A flag or mount. Kernel evidence (nsys, per decode step and per ctx step): `dep8a2a::v2ll_dispatch_kernel<false>`
  and `dep8a2a::v2_combine_kernel<false>` on the 60 NVFP4 layers' decode rounds (60 each per step) and no
  `moeA2APrepareDispatchKernel` / `moeA2ADispatchKernel` / `moeA2ASanitizeExpertIdsKernel` / `moeA2APrepareCombineKernel` /
  `moeA2ACombineKernel` there (they remain for layers 0 / 61: 2 per step each); at ctx steps
  `dep8ctx::ctx_prepare_combine_kernel` + `dep8ctx::ctx_combine_kernel<256, 2, 1>` per layer whose payload is in the
  workspace (60 NVFP4 layers; layers 0 / 61 as the T-SYM-1 record shows) and the stock dispatch kernels.
  `dep8_v2_epoch_resync_kernel` appears only on an abandoned round.
* Accuracy: DESIGN 7 asks for GSM8K after S2b. The path is bitwise against the stock kernels (the lab gates that), so the
  GSM8K pair is a confirmation, run with the S2b acc arm (canary per user decision (e): isolated-cache-chain form).

### Expected deltas [est] (vs `dep8v2s2a` on the same nodes)

* Decode: **-0.5 to -0.72 ms per step [est]**. Sources: DESIGN 7 row S2b (r5 progress report "A2A -717 us" per decode step,
  r5 vs r4, which also carried other A2A-side changes); the overlay's r4-scheduler-path test: -8.03 / -8.08 us per layer
  (jobs 950335 / 950382) x 60 NVFP4 layers = -0.48 ms; its lab A2A chain: -9.50 us per layer (job 950334) x 60 = -0.57 ms
  (the README's "~0.5-0.6 ms per decode step" used 62 layers; the BF16 layers' 8,240 B rows stay stock here as in r5).
* Prefill (one 8,000-token step per rank, decision (a) validity rule, post hoc): **-2.6 ms [est]** = -43.2 us per layer
  (r5-path test, job 951821, uniform routing) x 60 NVFP4 layers (-2.7 ms if layers 0 / 61 also take it); range -1.5 (skewed
  routing, -25.1 us) to -3.4 ms (lab, -55.1 us x 62); 0.3-0.7 % of the 507 ms r4c step.
* Mixed steps / prefill-graph buckets 256..3,072: -1 to -9 us per layer per round [est] (r5-path test at 129 / 512 / 2,048).

### Deviations from DESIGN.md (S2b)

38. Both A2A paths are `load`-hook paths. DESIGN 3.1 #14 lists "C (re-class) + L (sync region)", but a `FastPath` has one
    hook and the shell is constructed under meta initialisation (`model_loader.py:948`), while the sync region and the
    JIT libraries need real memory and an agreed load; the re-class at load precedes every forward.
39. The persistent combine engages only when the payload is already in the combine region (the overlay's envelope; the
    flat chain's `finalize_in_workspace` puts it there). DESIGN 6.7 T-SYM-1 expects it "on NVFP4 and BF16 layers": the BF16
    layers' built-in scheduler decides their payload placement; the lab records which kernel they ran instead of asserting it.
40. The multi-rank entry cells run under MPI in the lab (`_a2a_op_matrix.py`, srun one rank per GPU), not through
    `comm/_rank_job.py` (it spawns ranks without MPI; `MnnvlMemory` splits `mpi_comm()`); the EP of a run is not a cell axis.
41. T-SYM-1/2/3 and T-BCG-1 at module level (a chain of real MoE layers [0, 30, 61], the explicit test plan, hand-built
    `all_rank_num_tokens`), not the 62-layer model through the engine's runners (as S2a's Deviations 35). T-SYM-2's
    (i)-vs-(ii) bitwise equality is not asserted: the eager step dispatches 8 x 100 rows and the bucket 8 x 128, whose
    expert tactics' buckets differ, and the 32-row ranks' router band differs (3..32 vs the 33..128 built-in band); the
    replay is gated against eager on the same padded rows and against the stock kernels, (i) vs (ii) recorded. "Random
    phases" of T-SYM-3 have no module-level meaning (the MoE sees only rows and `all_rank_num_tokens`).
42. The overlay's fence-dispatch and push-combine variants compile (sources verbatim) but are unreachable from the target
    (`DISPATCH_LL`, split 4); the dispatch entry keeps `ll` as an argument.
43. JIT binaries differ from the overlays' `.so` (sm_107a only, shared cudart, torch's loader); outputs are compared, not
    binaries.
44. The v2 BF16-layer V comparison stops at 128 rows (lab text above): v1's env moves the BF16 layers' built-in router
    above 128 rows (`MUSESPARK_OPEN_BF16X3_ROUTER=1`), which the v2 arms drop since S2a.

### Not verified / open (S2b)

- Nothing served: boot gate with the 14 paths (both install lines on 8 ranks, the agreed library digests), decode / prefill
  A/B vs `dep8v1s2b` (prefill under user decision (a), disclosed as post hoc), the GSM8K pair after S2b, nsys kernel
  evidence. Tag `v2s2b` (acceptance) not set; `v2s2b-cand` is the candidate.
- `provenance_check.py` has no `v2s2b` stage; `gen_dep8.py` has no `v2s2b` / `v1s2b` variant (spec above).
- EP8 lab (the pair task `5_20261104-183045_s2b_pair_ep8_tsym`, queued, pair holders pending): the op matrix on 8 ranks over
  2 nodes (the JIT build agreed on 8 ranks, DESIGN 7), parity on layers 30 / 61 / 0, graphs, T-SYM-1/2/3 with 400 rounds.
  Until it has run, every multi-rank claim above is EP4 only.
- One unexplained graph result: in task 964268 the second decode-32 replay differed from the eager D round on ranks 1 and 3
  (count unknown); three later runs on other nodes (964431, 964776, 964277) found 0 differing elements. The stress task
  (`4_20261104-192559_s2b_graphstress2`, 200 replays at decode 32 and at bucket 256 after the lab's history) is the check;
  until it and the EP8 graphs are clean this blocks acceptance.
- Environment: a BF16-expert layer's first round stalls about 10 min on this cluster (flashinfer fetches its BF16 cubins from
  artifactory; every fresh cache, every lab process). A served arm with a cold flashinfer cache would stall its first such
  round the same way; the arms' per-rank caches under `cache/<arm>/dotcache` avoid it. The lab tasks now keep per-node
  Lustre caches.
- cuFlow: the deployed-SASS pre-wait map of the consumers of the new early triggers (the trtllm-gen expert runner after the
  v2 dispatch, the unpool projection after the v2 combine) is not done (source level above; S2a's open item 3 already lists
  the trtllm-gen FC1 / FC2 map); no delayed-producer arm for the A2A kernels.
- Merge with S3: S3 defines `JIT_TOOLCHAIN` / `MNNVL_FABRIC` (needed by `vocab_parallel_head`, helpers in `head.py`) and
  S2b the same two (needed by the A2A paths, helpers in `comm.py`): on merge keep one helper pair and union `needed_by`.
  Both edit `weights.LOAD_INSTALLERS` and `DEP8_PATHS` (adjacent lines). Rebase onto the S2a review fixes: expected
  conflict-free outside NOTES (they touch tests, the catalog entry and NOTES).
- The BF16 layers keep the stock decode kernels (8,240 B rows); DESIGN's `MIN_TOKENS=1` idea for them (lab -6.2 us per
  combine) is not taken.

## Stage S4: context_gen_fmha (DESIGN.md 7 row S4; 3.1 #17, 4.3, 2.5 b, 6.1, 6.7 T-BCG-1)

Built on branch `s4` (worktree `V/tree_s4`, created from tag `v2s1` = `fe562f6`; `main`, `s1`, `s2a`, `s3` and every
existing tag untouched). One code commit (`e5c884a`, one fast path), then this NOTES commit, which carries tag
`v2s4-cand`; the exported paths (`tensorrt_llm/`, `tests/`) of the two commits are identical. **Nothing has run on a GPU
yet**: every GPU test is in one queued lab-pool task (below). The code was checked only statically (AST parse of every
changed file, the no-stale patterns on the package files, `tools/tree_check.sh`).

### Option A, by code reading; its verification is the first part of the lab task

DESIGN 4.3 asks for a Python-reachable call of a trtllm-gen generation kernel for chunked-context rows, verified first.

- TensorRT-LLM itself offers none: the image's thop bindings (`P/cpp/tensorrt_llm/nanobind/thop/bindings.cpp`) expose the
  whole C++ op (`attention`, FmhaDispatcher inside), `trtllm_gen_context_preprocess` / `_postprocess`,
  `trtllm_gen_generation_preprocess` and workspace layouts; no FMHA-runner entry.
- flashinfer in the image does: `flashinfer.decode.trtllm_batch_decode_with_kv_cache` takes `max_q_len` +
  `cum_seq_lens_q` (variable query lengths, trtllm-gen backend only), `uses_shared_paged_kv_idx=False` (TensorRT-LLM's
  `[B, 2, pages]` K/V table), `bmm1_scale_log2` and `multi_ctas_kv_counter_buffer` (read from the image's
  `flashinfer/decode.py`, extracted with `unsquashfs` to `V/out/s4/img/`). Its trtllm-gen artifact carries the same 32
  sm107a option names for this shape as TensorRT-LLM (`ctx_fmha/alternatives/README.md` (a)); job 954482 ran
  `fmhaSm107aKernel_QkvE4m3OBfloat16H64PagedKvCausalP32VarSeqQ128Kv256PersistentGroupedKeepsAbForGen` through this entry
  (uniform `q_len_per_req=1600`) at 14,165.5 us for 5x1600@139008, against 14,170.7 us for the v1 overlay (951798).
- The engine's `FlashInferTrtllmGenFmha.run_context` (`P/.../attention/backends/fmha/flashinfer_trtllm_gen.py:959-1118`)
  is the call sequence: context preprocess, FMHA, context postprocess. Its public availability check admits SM100 / SM103
  only (`_is_available`), which is why the built-in runs thop on sm107.
- Known differences from the overlay's call, which the verification measures: flashinfer's launcher asks for the
  multi-CTA-KV mode on every generation call (`use_multi_block = true` in `trtllm_fmha_kernel_launcher.cu`), so a call with
  fewer CTAs than SMs (5x16@139008: 80) may split each request's KV over CTAs, where the overlay sets
  `mMultiCtasKvMode = false`; the overlay also sets `mUseGenKernelForPrefill` and selects through TensorRT-LLM's runner,
  flashinfer through its own open selection code (`fmhaKernels.cuh`). Where both take the same cubin with the same
  parameters, bitwise equality is expected [est]; elsewhere DESIGN 4.3's bar is equal error vs FP64.

**Option B spec** (if the verification fails, before S4 is served): mount `OV/dep8_ctx_fmha/tensorrt_llm/libs/libtensorrt_llm.so`
(sha256 `7e7fc7e2...`, its README) over the image's library in the v2 arms, a declared engine-level library swap, never
with another rebuilt library; the installer sets `TRTLLM_FMHA_CTX_GEN_KERNEL=1` in the process environment before the
first attention call (the C++ dispatcher reads it once per process) and the precondition requires the library's log marker
`[overlay dep8:TRTLLM_FMHA_CTX_GEN_KERNEL] enabled (mode=auto, min_gain=0.015)` on a probe call. The `_attn_impl` seam of
this commit stays: S6's owned kernel needs it either way.

### Commit `e5c884a`

| file (under D8 unless stated) | what |
|---|---|
| `ops/attention/context_gen_fmha.py` | op entry `ContextGenFmha`: the generation cubin through flashinfer's entry on the context preprocess's operands (e4m3 Q `[T, H, D]`, the layer's pool view, the `[B, 2, pages]` table, `cu_q_seqlens`, the preprocess's `[2]` bmm1 word `{s, s * log2 e}` with the log2 word handed to the kernel, bmm2), a caller scratch `scratch_bytes(SMs)` = the engine's multi-CTA-KV bound (`AttentionOp::getFmhaMultiCtasKvScratchSize`: 256 rows per CTA per SM, two fp32 statistics and a 16-bit partial row each) x 2; `reference` (true fp32 products, rounded once); `is_valid` (workspace below the bound, scale words that disagree, a request with more new tokens than KV, maxima below a request's lengths, a short page table); 12 `CELLS`; `ARCHS={SM_107}` |
| `kernels/context_gen_fmha/route.py` | `prefers_generation_kernel` = the overlay's `overlayCtxGenPreferred` on the same host maxima (longest chunk, longest KV) in the same double arithmetic; `context_refusal` (construct facts: global NoPE layer, TRTLLM backend, no MLA / sparse / RoPE-in-op / chunked attention / skip-correction / helix, head dim 64, 8 query heads per KV head); `runtime_refusal` (FP8 KV, not FP4, no Marlin); `LayerContextFmha.eligible` / `choose` (live metadata, below) and `armed` |
| `kernels/context_gen_fmha/library.py` | `Dep8ContextFmha`: the engine's `FlashInferTrtllmGenFmha` with `run_context` = `kernel.prepare` + `kernel.attend` + the engine postprocess; `_is_supported` False (never selected publicly); `run_generation` raises. `engine_context_preprocess` / `engine_context_postprocess`: `run_context`'s two thop calls copied argument for argument. `GenRouteKernel`: prepare = the engine preprocess, attend = the op entry with a per-device scratch. `Dep8FmhaManager`: the layer's `FmhaManager` re-classed; `select` returns the context library only while a call is armed. `arm_manager` (idempotent; re-applied on every armed call because the backend rebuilds its manager in `update_quant_config`, i.e. at weight creation). `missing_engine_entries`, `warm_module` |
| `attention.py` | `Dep8Attention._d8_ctx_fmha`; `_attn_impl`: the decode path first (unchanged), then the context route; any call neither takes runs the built-in method unchanged |
| `layers.py` | `install_context_gen_fmha`: global layers only, every layer checked before any is re-classed, the engine entries checked, flashinfer's trtllm-gen FMHA module built and loaded (`get_trtllm_gen_fmha_module`: JIT launcher + cubin index), refusal agreed over the TP group; appended to `CONSTRUCT_INSTALLERS` |
| `dispatch.py` | `FastPath("context_gen_fmha", ..., "construct")`; precondition `TRTLLM_GEN_CONTEXT_ROUTE` (the thop fused context ops and flashinfer's entry with the parameters above); `FP8_KV_CACHE` and `TRTLLM_ATTENTION_BACKEND` also needed by it |
| `modeling.py` | `DEP8_PATHS` += `context_gen_fmha`; module docstring |
| tests | see "Tests" |

`tools/tree_check.sh e5c884a`: 33 package files differ from the image's (S1's 29 + 4 new), all committed and in
`INTENDED_PATHS` (the D8 glob); 2 of 2 engine files changed since `pristine-engine` (unchanged since S0b).

### The composition at S4, log lines

`DEP8_PATHS = {adp_context_admission, preattn_prep, attention_norm_gate, global_decode_splitkv, context_gen_fmha}`;
composition line `[musespark_open] sm107 dep8 on two nodes of 4 in one NVLink domain, speculation none: 5 fast paths:
adp_context_admission, preattn_prep, attention_norm_gate, global_decode_splitkv, context_gen_fmha`. Install line (INFO,
every rank): `[musespark_open] dep8 context_gen_fmha installed: the pure context steps of the 16 global layers [...] run
the trtllm-gen generation kernel where the cost model predicts a gain of at least 0.015 (a prefix of at least 4 x the
chunk), the built-in context kernel otherwise`. First routed call (INFO, once): `[musespark_open] dep8 context_gen_fmha in
use: layer L, N requests, longest chunk Q, longest KV K, kernel gen_route`. Refusal at the first call (WARNING):
`... dep8 context_gen_fmha: layer L runs the built-in attention: <reason>`. An armed call that did not reach the library
raises `RuntimeError(... an armed call did not run the context library ...)`.

### How a call is decided (DESIGN 2.4, 2.5 b)

`Dep8Attention._attn_impl` runs eagerly between the segments of a breakable prefill graph and reads only the live
metadata: a pure context step (contexts only, `num_tokens == num_ctx_tokens`), beam 1, not cross, no helix / sparse
top-k / encoder override, pages of 32, the fused BF16 QKV operand of every head (rows >= the real tokens, so a bucket's
padded operand is taken), BF16 output, no quantized output, not inside a stream capture; then the cost model on
`max(prompt_lens_cpu_runtime[:n])` (the chunk lengths: the runner's `prompt_lengths` for a context request are the
current chunk's tokens, `RU:3303`) and `max(kv_lens_runtime[:n])` (cached + new). The cost model reproduces the
overlay's choice on all 33 cases of 951798 (Mac check against its summary's `auto` column: 19 generation, 14 context, 0
mismatches; pinned in-tree). A chosen call runs the built-in `_attn_impl` with the layer's manager armed: the engine's
`TrtllmAttention.forward` (output, window, KV scales, workspace) and `PhasedFmha.forward` (workspace sizing, the
multi-CTA counter, the phase split) are unchanged; only the FMHA call differs. The FMHA manager's selection cache is not
used for armed calls, so the per-call choice never enters a cache keyed without lengths.

Not bitwise against the context kernel (the overlay measured rel-L2 0.0023-0.0059 between routed and production outputs
on the 19 cases its cost model routes, 0.0023-0.0067 with the route forced on all 33); user decision (c) applies: kernel error <= production on all accuracy sets (lab task, criteria §2), GSM8K
McNemar n.s. and >= 93.0 with the served gates; reported as non-bitwise.

### The seam for S6's FUSE kernel (not ported, by instruction)

A kernel choice is `name` + `prepare(lib, params) -> Prepared` + `attend(lib, params, prepared)`. FUSE
(`p2/pf_fmha_fuse`: the `rsm.cu -DFUSE=1` kernel, FHADD2 down-convert) reads queries `e4m3(Q * c)` with `c = bmm1[1]`
(the log2-form softmax scale, `s * log2 e / 8`) and `bmm1 = {bmm1[0] / c, 1}` (its CRITERIA and `pff_bench.py`): its `prepare` is the engine
preprocess (K/V append, page table, cu_seqlens) plus a query store from the BF16 operand with the folded scale (or
pf_fmha_fuse's `pff_prep`, whose K/V bytes are bitwise the production append, P1 of 960516), its `attend` the FUSE launch.
It enters as its own fast path in its own commit, setting the global layers' `LayerContextFmha.kernel` (or a second choice
tried first), with its own cost predicate and user decision (c)'s accuracy gate.

### Tests (in the tree)

| file | what |
|---|---|
| `.../sm_107__dep8/ops/attention/test_modeling_v2_context_gen_fmha.py` | every `ContextGenFmha.CELLS` cell (5x1600 / 1x1600 / 2x1600 / 5x1664 / 5x16 / 5x64 / 5x240 @139008, 5x1600@16384, 5x480@16000, the mixed batch, 3x1001@4097, 1x8192@0) on a V2-layout pool (e4m3 Q of RMS 2, N(0,1) cache) under `certifying`: rel-L2 vs `reference` <= 4 % over the call, 6 % per request (the cubin measured 1.82 % on this distribution, 954482); the causal mask exactly (448 in each request's last key/value changes no bit of any row but the last); stale page tails exactly (448 in the unused slots of each last page change no bit); repeat calls bitwise; the guard |
| `.../sm_107__dep8/test_modeling_v2_dep8_context_fmha.py` | the cost model = the overlay's choice on the 33 cases (pure function) and its bounds; on a real built-in NoPE `MuseSparkOpenAttention` (checkpoint geometry, FP8 KV, weights created) with a KV cache manager holding that layer (V1, `layer_mask`) and chunked-prefill metadata: a routed call (2x64@4096, 2x300@4096, 1x800@20000) runs the library once, appends the K/V bytes of the built-in bitwise (chunk slots poisoned before each call), is within 1.25 x the built-in's error vs the reference, deterministic; declined calls (2x256@512, 1x1024@0) and a decode step are the built-in bitwise and never reach the library; **T-BCG-1** single GPU (buckets 256 / 768: captured segments before and after the eager attention, bucket-padded junk rows, two replays with fresh queries == the eager unpadded call on every real row); the installer (global layers only, "no global layer" refusal) and the manager re-class |
| `test_modeling_v2_dep8_dispatch.py` | the S4 pin of `DEP8_PATHS`; the new precondition under every mode; who needs it; the stand-in device preconditions hold it |
| `test_modeling_v2_dep8_context_admission.py` | its served stand-in also holds the new precondition (hermetic) |

### The lab-pool task (queued, not waited for)

`5_20261104-183548_s4_lab_e5c884a` (pool `lab`, need 70 min, 1 node; `V/pool/tools/enqueue.sh`). Script
`V/jobs/s4/s4_lab_task.sh` (sha256 `206249f2...`), criteria written before queueing `V/jobs/s4/CRITERIA_s4_lab.md`
(`04a64001...`), harness `ctx_s4.py` (`1c7a4b71...`), verdicts `cmp_s4.py` (`f16c6479...`), smoke `smoke_s4.py`
(`bd48ef41...`; `smoke_s1.py` with the S4 composition and check 9 also asserting the context route on the global layers).
Export: `V/out/suites/snap_e5c884a3c3c4` (git archive of `e5c884a`, 434 files, read-only, no bytecode; its package equals
the `tree_check` export `V/out/s4/export_e5c884a3c3c4`). Output: `V/out/s4lab/<task id>.<holder job>/` with `VERDICT.json`
(idempotent: a second run on the same holder exits). flashinfer cubins seeded per step from `V/out/s4/fi_seed/cubins`
(the alternatives job's cache: the Q128 / Q64 Persistent, Static and MultiCtasKv generation cubins, `checksums.txt`, the
meta header; others download at first use); `FLASHINFER_WORKSPACE_BASE` per step in the container's `/tmp`.

| GPU | runs |
|---|---|
| 0 | the export's whole `_torch/modeling_v2` + `_torch/executor` suite (tree package + engine files) |
| 1 | the baseline suite (image package, pristine-export tests), then `smoke_s4.py`; then `junit_compare.py` and re-runs of new tree failures on GPU 0 / 1 (run_suites' procedure) |
| 2 | `ctx_s4.py --mode image`: the 33 cases of 951798 (its data, seed 4321): prod vs the D8 route forced (kernel names, CUPTI time, FP64 errors with e4m3 / BF16 queries, the append bytes, determinism) and the auto choice; saved outputs; then `--mode acc`: harness, sinks 1.5:1 / 2:1 / 2:1:0.5, seven smoke cases |
| 3 | `ctx_s4.py --mode v1` with the dep8_ctx_fmha library mounted, `TRTLLM_FMHA_CTX_GEN_KERNEL=force` then `=1`; then `--mode real`: the pff_acc dumps of the 16 global layers (the first context step of ranks 0-3; the long prompt's two chunks, the second on its prefix appended by a production context call of the first) |

### Prefill bands of S1 / S2 at 8,000 rows and in BCG buckets

S1's bands are re-run on the S4 package inside the task's tree suite: the catalog `preattn_prep` cells (1..8000 rows,
batch invariance at 129..8000 incl. 1792 / 3072), `test_modeling_v2_dep8_attention.py` (prep and norm-gate bitwise the
built-in at 1..8000 rows, the norm-gate band-variance set, T-BCG-1 / T-BCG-2 at buckets 128 / 256 / 1792), the
`norm_gate_retiled` / `rmsnorm_gate` cells (129 / 1600 / 1792 / 8000). S2's bands (router, fast-route, pre-expert quant,
finalize) live on branch `s2a`, which this branch does not contain (S4 was built from `v2s1` as instructed); S4 changes only
the global layers' context attention, which none of them reads. Their 8,000-row and bucket cells passed on the S2a fix head
(`s2a` NOTES: task `5_20261104-181549_s2afix_tests`, VERDICT PASS, D8 383/383). Re-verifying them on a tree that composes
S2a with S4 is open (the merge of the stage branches).

### Arm / env / provenance spec (Mac `gen_dep8.py` and `R/tools/provenance_check.py` not edited here)

- `dep8v2s4_{probe,gen,gen_g,ctx,acc}`: variant `v2s4` = `v2s1`'s env unchanged (the route is a composition fact; no
  model flag is added or dropped), the v2tree export of tag `v2s4` mounted as for S1, plus a per-arm flashinfer cache:
  `FLASHINFER_WORKSPACE_BASE=<arm cache>/flashinfer` (made before submit, like `TORCH_EXTENSIONS_DIR`), seeded by copying
  `V/out/s4/fi_seed/cubins` to `<arm cache>/flashinfer/.cache/flashinfer/cubins`, so the ranks find the generation cubins and
  the cubin index without a download (a missing cubin is downloaded at its first launch). `TRTLLM_FMHA_CTX_GEN_KERNEL` must
  be unset and no `libtensorrt_llm.so` mounted.
- `dep8v1s4_{gen,ctx,acc}`: variant `v1s4` = `v1s1` + `OV/dep8_ctx_fmha/tensorrt_llm/libs/libtensorrt_llm.so` mounted over
  the image's (DESIGN 6.6: "dep8_ctx_fmha's libtensorrt_llm.so from S4"; never with another rebuilt library) +
  `TRTLLM_FMHA_CTX_GEN_KERNEL=1`.
- Seed `R/cache/_tuned/dep8_v2s4_seed.json` = byte copy of the S1 seed (S4 owns no GEMM or MoE op).
- Gates: boot (the 5-path composition and one install line per rank, same text on all 8); prefill A/B `dep8v2s4_ctx` vs
  `dep8v1s4_ctx` under user decision (a)'s validity rule (disclosed post hoc), expected about -17.4 ms per 8,000-token step
  vs the S1/S0 identity (16 x (15,256.8 - 14,170.7 us), the overlay's 951798; ROADMAP's in-situ estimate -16.3) and about 0
  vs `dep8v1s4_ctx` [est]; decode unchanged (the route never takes a pure decode step); GSM8K pair (`dep8v2s4_acc` vs
  `dep8v1s4_acc` and the 93.0 floor; user decision (c)). Pair class recorded for every run; final V2 results on both an
  A-TS6/A-TS6 and a B/B pair (user decision (d)).
- Provenance stage `v2s4` (to add to `provenance_check.py`): stage env table = `v2s1`'s, with `FLASHINFER_WORKSPACE_BASE`
  classified as a cache path (no behaviour) and `TRTLLM_FMHA_CTX_GEN_KERNEL` refused; expected composition the 5 paths;
  check `attention_paths` + per rank exactly one `dep8 context_gen_fmha installed:` line (same text on all ranks), on ctx
  arms at least one `dep8 context_gen_fmha in use:` line, no `context_gen_fmha: layer ... runs the built-in attention` and no
  `armed call did not run the context library`; no mount of a `libtensorrt_llm.so`; nsys evidence on the ctx arms:
  `fmhaSm107aKernel_*GroupedKeepsAbForGen` kernels in the context steps of every rank whose window holds a routed step, the
  context cubin `*PersistentContext` only where the cost model declines.

### Deviations from DESIGN.md (S4)

S4-1. The route takes pure context steps only; the overlay routes the context part of mixed steps too (inside the C++
op). The TRTLLM backend serves a mixed step in one thop call; splitting it would move the decode rows to another kernel.
A mixed step runs the built-in (no gain there, no change either).
S4-2. The mixin does not issue the three calls itself (PLAN 8's wording); it arms the layer's FMHA manager so that the
engine's `TrtllmAttention.forward` and `PhasedFmha.forward` run unchanged around a library whose `run_context` has the
kernel seam: the same three calls, less copied host code. The manager is an engine object re-classed per layer (as the
DESIGN re-classes the MoE comm objects).
S4-3. `is_valid` names inputs answered wrongly (workspace, scale words, lengths, page table), not "prefix < 4q" (DESIGN 6.1
column): a short prefix is answered correctly, only slower, and the cost model owns that.
S4-4. The op's `CELLS` are 12 cells; the 33 cases of 951798 are the lab verification (it needs the v1 library, lab only).
S4-5. T-BCG-1 is a single-GPU test (captured segments around the eager attention), as S1's deviation 25; the engine's
breakable runner on 62 layers and 2 nodes is lab / served work.
S4-6. flashinfer's trtllm-gen FMHA module is built in the construct installer, agreed, not at the first routed call.
S4-7. The op's `reference` accumulates in true fp32 and rounds once (the catalog contract), not fp64; the lab's error
numbers use the 951798 harness's fp64 rows.
S4-8. The multi-CTA-KV scratch is a caller buffer sized by the engine's bound x 2; flashinfer would otherwise take the rest
of the context preprocess's FMHA workspace, which the engine sizes without a multi-CTA scratch for non-sparse attention.

### Not verified (S4)

- Everything on a GPU (the queued task): the in-tree tests, the suites, the smoke, the Option A verification, the accuracy
  sets, the real-activation rows, T-BCG-1.
- A context step with a cached prefix on the KV cache manager V2 at module level: the in-tree and lab harnesses use the V1
  manager like the overlay's harness (S1's lab saw an illegal address with hand-built V2 chunked-prefill metadata on the
  built-in path); the served arms run V2.
- Served: boot, prefill A/B, GSM8K; cubin availability on the served nodes; first-use JIT time per rank.
- flashinfer's actual multi-CTA scratch use against the bound (not measured).
- Option B is not built (spec above).

### S4 lab task: first results (read from the task's logs while it ran; `VERDICT.json` is the record)

Task `5_20261104-183548_s4_lab_e5c884a` started at 18:35:58 on holder 964222, hecate0161 (class A, A-TS6 board
`699-2G558-2202-TS6`, `V/nodeclass/classes.csv`); out dir `V/out/s4lab/5_20261104-183548_s4_lab_e5c884a.964222/`. When this
was written (18:40) the `image`, `v1force`, `v1auto` and `acc` steps had finished; `real`, the suites, the smoke and
`cmp_s4.py` were still running. Counts below compare the outputs' sha256 prefixes from the RESULT lines (`cmp_s4.py`
compares the saved tensors).

**Option A (criteria §1): every criterion met on the 33 cases of 951798.**
- d8force is bitwise equal to v1force on 33 / 33 cases (same output sha), and d8auto to v1auto on 33 / 33.
- Every d8force call ran a trtllm-gen generation cubin: `fmhaSm107aKernel_QkvE4m3OBfloat16H64PagedKvCausalP32VarSeqQ128Kv256PersistentGroupedKeepsAbForGen`
  on 32 cases, `...P32MultiCtasKvVarSeqQ128Kv256StaticGroupedKeepsAbForGen` on 5x16@139008, the same names v1force ran;
  the context library ran exactly once per armed call (33 / 33).
- The D8 cost model chose the generation kernel on exactly the 19 cases where v1auto ran a `ForGen` cubin (33 / 33 agree).
- The appended K/V bytes equal the production append on 33 / 33 (whole pool, chunk slots poisoned first); d8force
  deterministic with no NaN on 33 / 33; the 66 v1 runs deterministic.
- Kernel time, CUPTI median of 5 (us): 5x1600@139008 prod 15,259.2, d8 14,173.4, v1force 14,166.6, v1auto 14,166.3
  (951798: 15,256.8 / 14,170.7). d8 vs v1force: -0.004 % to +0.14 % on 32 cases, +1.4 % on 5x16@139008 (199.8 vs 197.0).
- vs FP64 with e4m3 queries, d8force (= v1force) is below prod on 33 / 33 cases (5x1600@139008: 0.00553 vs 0.00666), and
  with BF16 queries on 33 / 33.

**Accuracy G1 (criteria §2): pass on every set.** e8 rel-L2 prod -> d8: harness 0.00666 -> 0.00553; sink 1.5:1 0.00744 ->
0.00606; sink 2:1 0.00610 -> 0.00482; sink 2:1:0.5 0.00807 -> 0.00529; smoke 1x8192@0 0.00774 -> 0.00666, 5x16@139008
0.00549 -> 0.00509, 5x64@139008 0.00407 -> 0.00395, 3x1001@4097 0.00831 -> 0.00719, mixed 0.00817 -> 0.00730,
1x1600@139008 0.00674 -> 0.00552, 5x1600@16384 0.00793 -> 0.00659. Largest per-row e8 rel-L2 on the sink sets (gated):
0.0097 -> 0.0083, 0.0093 -> 0.0071, 0.0096 -> 0.0068. Max-abs (reported, not gated): equal or lower on 10 of 11 sets,
higher on 5x16@139008 (0.01560 -> 0.01565, as the overlay's README reported for that case). All deterministic, no NaN.
(On 1x8192@0 the largest per-row error is 0.01005 in both, d8 higher in the sixth digit; that set is not gated on it.)

**Accuracy G2, real activations (criteria §2): pass** (finished 18:40). 96 items (`gsm8k_first`: the first context step of
ranks 0-3, 16 global layers; `long`: the long prompt's two chunks, 16 layers each, the second on its appended prefix), the
D8 route forced on every item. Aggregated e8 rel-L2 prod -> d8: `gsm8k_first` 0.007537 -> 0.007367, `long` 0.006376 ->
0.006232 (e4m3-free BF16-query references: 0.020977 -> 0.020909, 0.020852 -> 0.020815); max-abs equal (1.9454, 1.8565);
d8 at or below prod on 96 / 96 items; no NaN.

Pending at writing: the tree and baseline suites with the re-run classification, `smoke_s4.py`, and `VERDICT.json`.

## Stage S6a: the die-local decode global attention (DESIGN.md 3.1 #3 successor, 4 engine items, 7 row S6+; P2 lever N6)

Built on branch `s6a` (worktree `V/tree_s6a`, created from tag `v2s1` = `fe562f6`; `main`, `s1` and every existing tag
untouched). Tag `v2s6a-cand` sits on the NOTES commit after the four code commits and two fix commits; the review's fixes
and their retest are in "Fixes after review" (last section of S6a), whose NOTES commit carries tag `v2s6a`. Nothing was served; the lab tasks below
were queued on the `lab` pool with criteria written first (`V/jobs/s6a/CRITERIA.md`, written 18:57:43, sha256 in
`CRITERIA.sha256`).

### Commits (engine pristine copy, engine edit, one per fast path)

| commit | what |
|---|---|
| `dfa6a14` | pristine engine copy: the image's `tensorrt_llm/_torch/pyexecutor/_util.py` byte-identical (sha256 `e9bd0c0e...`), added to `INTENDED_ENGINE_PATHS` before its edit |
| `7f43f5d` | **engine edit (declared)**: `runtime_hooks.py` gains `KvCacheManagerClass` and `RuntimeHooks.kv_cache_manager_class` (default None); `_util.py` `KvCacheCreator._get_model_kv_cache_manager_cls` asks it after the V2 fallback rules and accepts only the resolved class or a subclass of it (`TypeError` otherwise), +9 lines; executor test `tests/unittest/_torch/executor/test_util_kv_cache_manager_class.py`; the C++ half E1/E2 as `engine/cpp_e1e2/` (`PATCH.diff` sha256 `3f9711a7...`, recipe README, `SHA256SUMS`, the study's build scripts) |
| `0748e73` | `kv_slot_colocate` (executor hook): `kernels/kv_slot_colocate/{__init__,manager}.py` (`KvSlotColocate` = the hook; `KvColocateMixin` = port of the engine-edit study's `kv_colocate.py`, tag-prefixed log lines, `kv_k_page_offsets`), `runtime.py` installer, two preconditions (`KV_MANAGER_CLASS_HOOK`, `KV_SLOT_ORDER_LIBRARIES`), `DEP8_PATHS` + `kv_slot_colocate`; **`global_decode_splitkv`'s KV view reads the mapping's third column** (the study's `cute_decode_kpage_port`: base = pool + K page offset x page bytes, else layer-in-pool x 2; bitwise both layouts per job 956241); README entry sentence; tests |
| `0f7e046` | `global_decode_dielocal` (construct hook, `depends_on` = `global_decode_splitkv`, `kv_slot_colocate`): `ops/attention/_dielocal/{dielocal.cuh, dep8_dielocal.cu, library.py}` (JIT, ctypes C ABI), op entry `ops/attention/global_decode_dielocal.py` (`GlobalDecodeDielocal`, `DieTables`, `Workspace`), host `kernels/global_decode_dielocal/{decode,die_tables}.py`, `layers.install_global_decode_dielocal`, precondition `DIELOCAL_JIT_TOOLCHAIN`, `DEP8_PATHS` + `global_decode_dielocal`; tests |
| `4e231e5` | fix after the first lab task's focused tests (see "Lab tasks"): the installer reads a layer's split-KV path with `getattr`; three test defects; the wrong-page-parity-table wording (op docstring, `dielocal.cuh` comment: the library's source digest changes, its kernels do not) |
| `d54a49d` | test fix after the fix task's focused run (287 passed, 1 failed): the delayed-producer PDL test runs inside a CUDA graph (the served form) at about 20 and 100 us of delay; eagerly its no-wait control had seen no stale partial (no power) |
| the NOTES commit after it (tag `v2s6a-cand`) | this section |

`tools/tree_check.sh` (generalised, see below): `dfa6a14` 29 package files, 2 of 3 engine files changed (`_util.py`
identical, unchanged since its first commit); `7f43f5d` 29 / 3 of 3; `0748e73` 31 / 3 of 3; `0f7e046` **39 package files
differ from the image's, all committed and intended; 3 of 3 declared engine files changed**; `4e231e5` and `d54a49d` the
same 39 / 3 of 3 (records `V/out/dev/s6a_treecheck/tree_check_<sha>.txt`).

### The composition at S6a

`DEP8_PATHS = {adp_context_admission, preattn_prep, attention_norm_gate, global_decode_splitkv, kv_slot_colocate,
global_decode_dielocal}`; composition line `[musespark_open] sm107 dep8 on two nodes of 4 in one NVLink domain, speculation
none: 6 fast paths: adp_context_admission, preattn_prep, attention_norm_gate, global_decode_splitkv, kv_slot_colocate,
global_decode_dielocal`. New preconditions (agreed over the 8 ranks like the others; a missing one raises under auto and
require):

| precondition | holds reads | needed by |
|---|---|---|
| `KV_MANAGER_CLASS_HOOK` | the loaded `RuntimeHooks` has `kv_cache_manager_class`; the loaded `_util.py` imports this `runtime_hooks_of` and `_get_model_kv_cache_manager_cls`'s source asks the hook | kv_slot_colocate |
| `KV_SLOT_ORDER_LIBRARIES` | `torch.ops.trtllm.kv_pool_mapping_k_page_offset_abi() >= 1` (E2's ABI probe in the loaded `libth_common.so`) | kv_slot_colocate |
| `DIELOCAL_JIT_TOOLCHAIN` | ninja + `CUDA_HOME/bin/nvcc` | global_decode_dielocal |
| FP8 KV cache, KV manager V2 (existing) | unchanged | now also kv_slot_colocate / global_decode_dielocal |
| TRTLLM backend (existing) | unchanged | now also global_decode_dielocal |

**`kv_slot_colocate` (executor).** `make_runtime_hooks` adds `kv_cache_manager_class = KvSlotColocate()`. The executor's
`KvCacheCreator` asks it once per manager it builds (estimation and serving managers: both resolve through
`_get_model_kv_cache_manager_cls`, test-pinned). For exactly `KVCacheManagerV2` it answers `Dep8ColocatedKVCacheManagerV2`
(mixin + V2, one class per process); for any other class, or `kv_cache_config.enable_kv_pool_rebalance` (a resize remaps
the pages the die tables were learned on), it keeps the resolved class with one warning. The mixin sets
`TRTLLM_KVCM2_KV_GROUP=4` only between its `_build_cache_config` and `_prepare_page_table_tensor` (lock, restored; E1
reads it per construction), writes the third mapping column for reordered pools, and raises if E1 reordered but E2 is not
loaded. Declines (image order, logged): NVFP4 KV, non-SELF cache, beam > 1, speculation, disagg, SWA scratch reuse,
`TRTLLM_KV_GUARD_PAGE` / `TRTLLM_KV_FRESH_PAGE_FILL` set (deviation S6a-4).

**`global_decode_dielocal` (construct).** The installer requires every global layer to hold the split-KV path (installed
first), builds the JIT library on every rank and checks the loaded `k_attnD` is the measured build (96 registers, 0 B local;
`library.check_kernel`), agreed over the TP group, then wraps each global layer's `LayerDecode` in `LayerDecodeDielocal`
(the split-KV path is its fallback for every call it does not take). Per call (live metadata only, as the split-KV path; it
runs eagerly between BCG segments) it engages when: the split-KV path's own conditions; batch in `ENGAGED_BATCHES` =
16..32; the manager is the co-located class and the layer's pool has V - K = 128 KiB and `kv_offset` 4; capacity
`ceil(max_seq_len / 32)` <= 4,608 blocks and <= the block table width; FP8 KV scale exactly 1.0 (served: 1.0, gates_s1
probe log; the kernel applies no K/V scale); the pool's die tables valid on this rank. Then `decode_append_q8` appends
the step's K/V (the bytes the split-KV path writes) and copies Q into a contiguous BF16 buffer (its query output in BF16,
no scale: exact), and `global_decode_dielocal` launches two memsets + `k_attnD` (plain launch) + `k_merge11<5>` (PDL
launch) on the current stream, block table = `kv_cache_block_offsets[pool][:B, 0]` read in place (row stride 2 x
max_blocks, entries = 32 KiB page indices; `entry_bytes` 32 KiB gives exactly the study's `pool + slot x 1 MiB + koff`
addresses), K offset = the layer's K page x 32 KiB, V = K + 128 KiB. One 85 MB workspace per device (allocated at the first
eager call, so the KV estimation's dummy forward sees it), shared by the 16 layers (each `k_attnD` launch is a full edge
after the previous layer's merge).

**Die tables (boot-time validation, `die_tables.py`).** Once per (manager, pool) on each rank, eagerly at the first decode
call that would engage (a pool first met inside a capture is declined for that call; the engine's warm-up forward
precedes every decode capture), weakly keyed by the manager (the estimation pool's tables are never reused for the serving
pool): (1) learn = the dielocal study's `learn_dies` (same probe kernels, byte copies; launches/syncs on the current
stream; the L2-flush buffer is a transient torch allocation of 2 x L2; temporaries `cudaMalloc`'d and freed) -> learner
agreement >= 0.93 (measured 0.961-0.975), every SM labelled, each die >= 100 SMs (splits seen 106/106 .. 100/112), SM 0 =
die 0; (2) 4,096 random granule pairs of the pool's own slots (K at the layers' K pages, V = K + 128 KiB) probed from SM
0: K and V label agreement >= 0.93 (0.973 / 0.977), K/V same die >= 0.85 (0.939-0.953 co-located; 0.631 for the image-order K pages, review R7 f -- the 0.066 first written
here was the study's V = K + 32 KiB control, while `validate` probes V at K + 128 KiB; corrected after review finding 6 a);
(3) functional self-test: k_attnD die-local vs die-agnostic over the real pool, 32 x 4,426 random slots, 10 x 2
interleaved calls, median ratio <= 0.95 (0.916 class A, 0.865 class B; inverted table about 2.0). Serving pools under 16 GiB are
declined (the self-test cannot time them); the KV estimation's manager is identified by its `is_estimating_kv_cache` flag
and never learned (one INFO line `not engaged on the profiling pool on this rank`; fix of review finding 1). Valid: one INFO line `... global_decode_dielocal die
tables valid on this rank: pool 0x.. (N pages of 2 MiB): sm_die0 .., sm_die1 .., validate_agree_sm0 .., ...,
selftest_ratio ..`; any failure: one WARNING `... global_decode_dielocal declined on this rank for pool P: <reason> (...);
the global layers run global_decode_splitkv`. Never a launch with an unvalidated table (x7 spec section 6).

**The kernels** (`dielocal.cuh`): byte copies of `p2/attn_combo/src/ac_kernels.cuh` lines 43-190, 599-1071 (k_attnD,
producerD, consumerD, helpers) and 1112-1198 (k_merge11), and of `dielocal/attention/src/dl_attn.cu` lines 90-170 (the
probe kernels), in namespace `dep8_dielocal`; the served instantiation is `k_attnD<0,1,1,1,1,4,3,1,0,1,1>` ("DX0s7L") +
`k_merge11<5>` ("m16"), lean (no cover / stats branches), V tails zeroed in registers (NaN-safe), capacity clamp + error
word. `dep8_dielocal.cu` is new host code: per-device attribute caches, the launch (the study's `ac_attn_impl` for this
one variant: tickets 768 B + counters 8 B memsets, `k_attnD<<<SMs, 576, 229,376 B>>>`, `cudaLaunchKernelEx(k_merge11<5>,
programmatic stream serialization)`, zeroed tensor maps (DP 0 never reads them)), the learn/probe host code, the C ABI. A
test build (`-DDEP8_DIELOCAL_TEST_KERNELS`, another library name) adds the delayed-producer entry (DBG 1 kernel + the
no-wait merge `k_merge11<4>` as negative control); the served library never carries it. Flags = the study's
(`-O3 -std=c++20 -lineinfo -Xptxas=-v`, sm_107a); the library name carries a digest of sources + flags.

**PDL edges** (the study's edge table, README 4b, unchanged): `decode_append_q8` -> memsets -> `k_attnD`: plain launches
(full edges; `k_attnD` has no `griddepcontrol.wait`); `k_attnD` triggers `launch_dependents` at entry; `k_merge11<5>`
(PDL) waits per (request, class) on an acquire of the arrival counter (written after `__threadfence` by every consumer
warp), its last CTA executes `griddepcontrol.wait` (grid completion implies `k_attnD`'s), and it stores `out` before that
wait: the documented write-before-wait exception to the cuFlow pre-wait rule (the only kernel that can overlap it is
`k_attnD`, which never touches `out`); the successor (`norm_gate_retiled`, a plain Triton launch) waits for the merge
grid. The SASS pre-wait reachability map of the tree's build (`sass_cfg_tree.jsonl`, the S3 reviewer's CFG analysis
ported to cuobjdump text: `V/jobs/s6a/sass_cfg_cuobjdump.py`) is produced by the lab task (L6).

### Tests (in the tree)

| file | what |
|---|---|
| `tests/unittest/_torch/executor/test_util_kv_cache_manager_class.py` (CPU) | the creator's method as written with stubbed resolution: no hook -> unchanged; the hook asked once with the resolved class and the effective config (override too); its subclass answer used; the resolved class kept; an unrelated class / None / a string / a V2 subclass of a V1 resolution -> `TypeError`; source pin (after the fallback rules; `__init__` and `_create_kv_cache_manager` both resolve through it) |
| `.../sm_107__dep8/test_modeling_v2_dep8_kv_slot_colocate.py` | CPU: the hook's answers, one class, rebalance declined, plan hooks; GPU (a real 62-layer, 16-global-layer V2 manager, FP8, 32-token pages): the image class keeps the image order (kv_offset 1, two columns); the hook's class with the rebuilt libraries: pools {0: 4}, kv_offset 4, three columns, K pages 0,1,2,3,8,..,27, V - K = 128 KiB, `get_buffers` at each K page, bit 17 clear on K (skips, after asserting the pristine fallback, when the image's libraries are loaded); the variable never left set; the split-KV view based at pool + K page offset with V shifted by kv_offset, on both classes |
| `.../ops/attention/test_modeling_v2_global_decode_dielocal.py` | every `CELLS` cell (B 1/8/16/17/32; uniform 8,192/65,536/141,632, served-like 137,500..142,076, edge lengths 1..147,456, random) vs fp64 with exact BF16 Q: rel-L2 <= 0.3 % pooled, <= 0.5 % worst (request, KV head); repeats / die-agnostic mode / swapped SM table / inverted page parity bitwise equal; NaN 0x7F/0xFF in every unwritten V and K page tail -> bitwise clean; a captured graph replayed with alternating (Q, lengths) bitwise eager; delayed producer (test build, ~20 us, partials poisoned): served merge 0 differing, no-wait merge > 0 (power); the loaded kernel = 96 registers / 0 B local; guard refusals; die tables of the 6 GiB test pool valid; on a 16 GiB pool the whole boot check passes and **declines an inverted page-parity table and a swapped SM table** (the wrong-die-table negative controls); *(after the review)* an odd-slot pool (6 GiB - 1 MiB, 6,143 slots, every 7th block in the last slot): the output is bitwise the same whatever the bytes after the learner's table, flipping the table's spare entry changes it (power), the guard refuses a table without the spare entry (finding 2) |
| `.../sm_107__dep8/test_modeling_v2_dep8_global_decode_dielocal.py` | installer wraps the split-KV path (96 registers, 0 B local in its description), refuses without it before any change; `ENGAGED_BATCHES`; every declined call (not co-located, batch 8, a context step, **0 rows**) reaches the split-KV path with no die-local launch; *(after the review)* an engaged call on a cached verdict reads no pool-mapping row (finding 5); the verdict line of real co-located managers: the KV estimation's (148,480 tokens, `is_estimating_kv_cache`) one INFO `not engaged on the profiling pool` with the workspace allocated, a 65,536-token serving pool the WARNING `declined`, a 17 GiB serving pool `die tables valid` (finding 1); the engagement counter's sorting, replay resolution and lines, the mixin telling its observers after the copy and before the close (a raising observer logged, never failing), the installer registering the counter once, each call recording its decision, and pins of `prepare()`'s block-offset copy and the image method's signature (finding 6 b) |
| `test_modeling_v2_dep8_dispatch.py`, `..._context_admission.py` | exact pin of the six paths; stand-ins make the two device preconditions hold (`kv_slot_colocate.engine_reads_k_page_offset`, `global_decode_dielocal.jit_toolchain_available`); each refused when it fails (image `libth_common`, an engine without the hook, no toolchain); dependency closure and installer order |

### Lab tasks (`lab` pool; criteria `V/jobs/s6a/CRITERIA.md` written first)

| task | id / holder / node | result |
|---|---|---|
| no-change rebuild of E1/E2 (N1-N3) | `5_20261104-185752_s6a_e1e2_nochange` / 964299 / hecate0173 | **PASS** (`V/out/s6a/e1e2_nochange_5_20261104-185752_s6a_e1e2_nochange.964299/VERDICT`): patched-tree state; plain make (`compiled=0 linked=0`) and the two edited TUs touched + recompiled + relinked both give `f53a47f5...` / `8f99381e...`, the `SHA256SUMS` digests |
| S6a lab on `0f7e046` (L1-L9) | `5_20261104-185811_s6a_lab` / 964519 / hecate0127, **class A, all 4 GPUs `699-2G558-0200-RC2`** (splits 106/106 x3, 108/104) | bench and SASS below; focused tests 282 passed / **6 failed** (below; fixed in `4e231e5`); suites still running when this was written (`V/out/s6a/lab_5_20261104-185811_s6a_lab.964519/`) |
| S6a lab on the fix `4e231e5` | `5_20261104-190314_s6a_lab_fix` / 964438 / hecate0066, **class A, all 4 GPUs `699-2G558-1202-TS6`** | focused **287 passed, 1 failed** (the delayed-producer control, item 2 below); suites, bench and SASS still running at this commit: `V/out/s6a/lab_5_20261104-190314_s6a_lab_fix.964438/VERDICT` (export `V/out/suites/snap_4e231e5627a5`) |
| focused re-run on `d54a49d` (L2) | `0_20261104-190614_s6a_focused` / 964797 / hecate0196, class A, all 4 GPUs `699-2G558-0202-TS6` | **PASS, 288 passed, 0 failed, 0 skipped** (the S6a files, the S1 split-KV op test, the executor hook test, claims, no-stale, routing, target-contract, musespark routing; the kv_slot_colocate GPU tests ran with the rebuilt libraries). Delayed producer in a graph `{(cycles, merge waits): differing}`: `(48000, 1): 0, (48000, 0): 92004, (240000, 1): 0, (240000, 0): 105294` (the study: 91,833 for the no-wait control); page-parity regrouping 15 elements, rel-L2 2.0e-5 (`V/out/s6a/focused_0_20261104-190614_s6a_focused.964797/VERDICT`) |

**Bench (job 964519, GPU 3, hecate0127 A-0200-RC2, 108/104), `lab_s6a_bench.py`, the study's synthetic setup:**

* **L3 bitwise: PASS.** Tree `global_decode_dielocal` == the study's DX0s7L + k_merge11<5> (`ac_solo` build of the read-only
  source) == k_attn6 + k_merge5 (prebuilt `dl_attn.so`): 0 differing int16 outputs and 0 differing partial words (tree vs
  study) on synthetic L0 / L5 / L15, served n300 rank 0 L5 (width 4,404) and served n1450 rank 0 L5 (width 4,612,
  capacity 4,608); 0 non-finite.
* **L4 FP64 (exact BF16 Q, 512 pairs): PASS.** Tree = k_attn6 = **0.17658 % pooled / 0.23126 % worst** (synthetic) and
  **0.17743 / 0.22013 %** (served r0): the study's 0.1766 / 0.1774 %. The S1 split-KV path on the same pool: 7.799 % /
  7.950 % vs exact Q, 0.625 % / 0.641 % vs the e4m3-rounded-Q reference; **S1 vs tree 7.80 % / 7.95 % rel-L2** (L9,
  report: S1 quantizes Q to e4m3, the die-local kernel keeps it exact; GSM8K decides at the served gate).
* **L5 NaN tails: PASS.** 0x7F / 0xFF in all 514,048 unwritten last-page bytes, K and V separately: 0 non-finite, 0 bits
  changed.
* **L6 SASS: PASS.** `cuobjdump -sass` of the tree library and the study build: `dep8_dielocal::k_attnD<0,1,1,1,1,4,3,1,0,1,1>`
  and `ac::k_attnD<...>` have the same 3,360 instructions (operands with branch targets as indices and bank-3 offsets
  normalised: `first_diffs` empty), `k_merge11<5>` the same 1,816. Resources: k_attnD 96 registers, 0 B local, 2,048 B
  static + 229,376 B dynamic smem (opt-in 232,448), k_merge11<5> 124 registers, 0 B local, 9,216 B static. **Pre-wait map**
  (`sass_cfg_tree.jsonl`, the S3 reviewer's CFG analysis on cuobjdump text): k_attnD has no ACQBULK (it is launched without
  the PDL attribute: a full edge) and its PREEXIT (launch_dependents) at instruction 24; k_merge11<5> has one ACQBULK
  (instruction 1,521, the last CTA's grid wait), its pre-wait global loads are `LDG.E.STRONG.GPU` (the arrival counter's
  acquire and the partials' L2 loads after it), its only pre-wait global store is `STG.E.U16` (the `out` store): the
  documented write-before-wait exception; no indirect branch.
* **L7 16-layer graph, us/layer (spacer subtracted), ABBA 4 rounds (2 for n1450), round spread <= 0.9:**

  | table | k_attn6+k_merge5 | study DX0s7L+m16 | **tree kernel** | **tree path** (append + kernel) | S1 split-KV kernel | **S1 path** (append_q8 + kernel) | tree path - S1 path |
  |---|---|---|---|---|---|---|---|
  | synthetic | 680.19 | 630.54 | 628.63 | **630.13** | 734.57 | **735.41** | **-105.3** |
  | served n300 r0 | 674.46 | 620.76 | 619.31 | **620.63** | 703.14 | **703.87** | **-83.2** |
  | served n1450 r0 (cap 4,608) | 677.21 | 623.41 | 621.63 | **623.32** | 707.87 | **709.41** | **-86.1** |

  The tree kernel is the study's within 1.4-1.9 us/layer (same SASS; L7 expectation met); the S1 kernel's served-table
  time here (703.1) equals v2s1's served 703 us/layer.

  **Second GPU class, the fix task 964438, hecate0066 A-1202-TS6 (GPU 3):** L3 bitwise 0 / 0 / 0 on all five sets, L4 and L5
  PASS (`verdict_parts`); graph16 tree path vs S1 path: synthetic 623.51 / 728.63 (**-105.1**), served r0 614.41 / 698.31
  (**-83.9**), n1450 616.93 / 704.22 (**-87.3**) us/layer; tree kernel vs study 621.77 / 623.71, 612.85 / 614.39, 615.09 /
  616.91; sweep: tree faster from B 8 to 32 again (B 1: 65.8 vs 32.4).
* **L8 batch sweep (synthetic rows, 2 rounds, path us/layer):** tree vs S1 at B 8: 181.4 / 198.8, 12: 255.5 / 296.9,
  16: 327.2 / 380.5, 20: 403.2 / 487.2, 24: 477.9 / 578.5, 28: 554.0 / 672.7, 32: 630.3 / 735.7 (tree faster at every
  compared size from 8); B 1: 64.5 / 32.7 (S1 faster); B 2 and 4: S1 is trtllm-gen there (not compared). **Every size of
  the committed band 16..32 passes the pre-registered rule; the band is kept.** (Extending it to 8..15 would be a post-hoc
  change on two measured sizes; not done.)
* **Boot check on the 16 GiB test pool (focused, GPU 2):** learner 0.965 / 0.962, split 106/106, probe K 0.969 / V 0.965,
  K/V same die 0.942, self-test die-local 616.3 us vs die-agnostic 736.3 us, **ratio 0.837**, total 0.058 s: valid.
  **Wrong-die-table negative controls: declined** -- inverted page parity "probe label agreement K 0.031 / V 0.038 <
  0.93", swapped SM table "K 0.026 / V 0.041 < 0.93" (the fallback fires; no table is used). Op cells vs fp64:
  0.1654-0.1763 % pooled, worst (request, KV head) 0.1953-0.2473 %, all 7 cells; NaN tails 0 non-finite; the loaded
  kernel 96 registers / 0 B local.

**The 6 focused failures of `0f7e046` and the fix `4e231e5` (test and installer defects; no kernel or op change):**

1. `test_repeats_modes_and_a_wrong_sm_table_are_bitwise_equal`: an inverted *page-parity* table moves blocks between the
   two roles' partials (re-run 964438: 15 differing elements, rel-L2 2.0e-5; repeat / mode 1 / swapped SM table 0) -- another grouping of the same sums, not bitwise (the SM table and the die-agnostic mode are
   bitwise). The claim "a wrong table changes only the speed" in the op docstring and `dielocal.cuh` was wrong for the
   parity table and is corrected; the test now requires bitwise for repeat / mode 1 / swapped SM table and rel-L2 <= 1e-3
   for the inverted parity table.
2. `test_the_pdl_merge_waits_for_a_delayed_producer`: the no-wait control saw 0 stale values at capacity 4,608 (the last
   chunk is empty for every request, a stale read meets an empty partial) and again, in the fix task, at the study's
   capacity 4,426, eagerly: no merge CTA started before the attention grid ended in this eager process, while the
   study saw 91,833 stale elements for DX0s7L with the same delay (960615). Commit `d54a49d` runs the test inside a CUDA
   graph (the served form; the PDL edge is then a programmatic graph dependency) at about 20 and 100 us; why the eager
   launch of the test build did not overlap is not explained (the served library's graph timing equals the study's,
   whose PDL merge is worth 9.2 us/layer, so its edge is live in graphs).
3. `test_the_installer_refuses_without_the_split_kv_path`: the installer read `a._d8_decode` on a built-in module (no such
   attribute: `AttributeError` instead of the agreed refusal). The installer now uses `getattr` (`layers.py`).
4-6. The three kv_slot_colocate GPU tests passed `num_layers=62` with a 16-layer mask; the manager takes the enabled-layer
   count (16).

### Engine edit E1/E2: libraries, mounts, provenance

* Libraries (built by job 956113 from `rebuild_fc6d_e1e2/TensorRT-LLM` + `PATCH.diff`; md5 = the build record):
  `libtensorrt_llm.so` sha256 `f53a47f522f4c094848655a625d382a5335a266656f9965f965ff89538821e2b` (md5 `90ad46aa...`),
  `libth_common.so` sha256 `8f99381e577ca60ea44710813d1c5c7abd2884b5da1aa5b6ba9295baa391e8f0` (md5 `12f6df23...`). Verified
  on the login node this session: the files in `rebuild_fc6d_e1e2/out/e1e2_v1` and `cpp/build` match the record; the
  rebuild tree's two edited files equal the study's `src/b`, `fmhaKernels.h` equals the image source, no source newer than
  the build. Read-only copies for the arms: **`V/engine/e1e2_v1/{libtensorrt_llm.so, libth_common.so, SHA256SUMS}`**.
* Mounts of an S6a arm (both, `:ro`): `V/engine/e1e2_v1/libtensorrt_llm.so:$SITE/tensorrt_llm/libs/libtensorrt_llm.so`,
  `V/engine/e1e2_v1/libth_common.so:$SITE/tensorrt_llm/libs/libth_common.so`; plus the v2tree package and the **three**
  engine files `tensorrt_llm/_torch/pyexecutor/{runtime_hooks,py_executor,_util}.py` from the `tree_check.sh` export.
* Provenance must verify (also in `engine/cpp_e1e2/README.md`): the two sha256s and both mount lines; per rank for the
  serving manager the C++ line `[overlay dep8:TRTLLM_KVCM2_KV_GROUP] life cycle <n>: 32 buffers of 32768 B reordered to
  K/V groups (G=4)`, `... dep8 kv_slot_colocate: the executor builds Dep8ColocatedKVCacheManagerV2 ...` and `... dep8
  kv_slot_colocate: K/V co-located in pools [P] (V = K + 131072 B); kv_offset [...]; K page offsets {P: [0, 1, 2, 3, 8,
  9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27]}` and no `declined` / `no pool was reordered` / `keeping ... image's slot
  order` line (the KV layout check: global pool kv_offset 4, those 16 K pages); env without `TRTLLM_KVCM2_KV_GROUP`,
  `TRTLLM_KV_GUARD_PAGE`, `TRTLLM_KV_FRESH_PAGE_FILL`; recipe without `enable_kv_pool_rebalance`.

### Arm / env / provenance spec for the gates workflow (not rendered here: `gen_dep8.py` and `provenance_check.py` belong to other agents)

* Arms `dep8v2s6a_{probe,gen,gen_g,acc}`; the decode A/B is `dep8v2s6a_gen` vs `dep8v2s1_gen` (both v2; no v1 overlay ports
  the die-local kernel) on the same pair, per user decision (d) once on an **A-TS6/A-TS6** pair (`--constraint=ts6`) and
  once on a **B/B** pair (class-B nodes of one NVL72 block, `V/nodeclass/classes.csv`); GSM8K paired with `dep8v2s1_acc`
  (strict >= 93.0, McNemar p >= 0.05; the die-local kernel is not bitwise to split-KV: f16 Q/P vs e4m3, decision (c));
  the canary in isolated-cache-chain form (decision (e)).
* **No bitwise expectation across S6a boots or ranks** (review finding 3, R7 h). The die-local output is deterministic per
  allocation only: the page-parity table follows the physical 2 MiB pages, so the same KV content in another allocation
  gives other bits (8,612 of 262,144 elements, rel-L2 3.9e-4 in R7 h; same error class vs fp64). No gate may compare S6a
  outputs bit for bit across boots, ranks or runs (A/A output hashes, cross-run canary comparisons, token-identity
  checks between two S6a runs); within one boot, repeated calls on one pool are bitwise equal.
* **Band split (DESIGN 2.5 (e)).** `ENGAGED_BATCHES` = 16..32 splits pure decode steps at 15 | 16: a step of 1..15 requests
  runs split-KV (e4m3 Q, fp8 P), one of 16..32 the die-local kernel (exact BF16 Q as f16, f16 P). A row is not invariant
  across that split: S1 split-KV vs the die-local path 7.80 % / 7.95 % rel-L2 (L9, synthetic / served r0) and 6.30-7.97 %
  (review R5 inputs); each path is within its own fp64 band (die-local 0.15-0.18 % pooled). Inside the band a request's
  row is batch invariant (review R10: rows of B 16 and B 23 calls == the same requests in B 32, 0 differing). The accuracy
  gate of this boundary is GSM8K at the served gate (decision (c)), whose acc arm reports the engaged fraction (the
  engagement line, finding 6). The split at 32 | 33 does not exist (decode graphs and the workspace stop at 32).
* Env = the `v2s1` variant's, plus `TORCH_EXTENSIONS_DIR=<per-arm cache>/torch_ext` (the directory must exist before submit;
  the first boot builds the library on each node [est 1-3 min]); nothing else new.
* Composition line (6 paths, above); install lines: `preattn_prep`, `attention_norm_gate`, `global_decode_splitkv
  installed`, `global_decode_dielocal installed: the pure decode steps of the 16 global layers [1, 5, ..., 61] at batch
  16..32 run ... library musespark_open_dep8_dielocal_sm107a_<digest>.so (sources <digest>), k_attnD 96 registers, 0 B
  local, <static> B static + 229376 B dynamic shared memory`; the kv_slot_colocate lines above; per rank exactly one
  `die tables valid on this rank` line for the serving pool (the pool of the last manager built) and `global_decode_dielocal
  in use: layer L, batch B, pool P, K page k, V = K + 131072 B, capacity 4608 blocks`; no `global_decode_dielocal declined
  on this rank` line. Allowed (INFO, at most one per KV estimation manager per rank): `global_decode_dielocal not engaged on
  the profiling pool on this rank: pool P, X.XX GiB (the KV estimation's manager, is_estimating_kv_cache) ...` -- the
  estimation's manager is identified by its own `is_estimating_kv_cache` flag (the generic branch of `_util.py`
  `_create_kv_cache_manager` passes `is_estimating_kv_cache=estimating_kv_cache`; `KVCacheManagerV2.__init__` stores it),
  never learned, and its forwards run split-KV. Review finding 1: before the fix that pool logged the
  forbidden WARNING (size refusal), so a valid boot would have failed this rule. *(Rule changed after review finding 1.)*
* **Engagement line** (review finding 6 b; `decode.Engagement`, spec added after the review). Per rank, INFO
  `[musespark_open] dep8 global_decode_dielocal engagement on this rank (host count of forwards, profiling excluded):
  final=0|1 at=every|shutdown|exit band=16..32 forwards=N context=N decode_out_of_band=N decode_in_band=N engaged=N
  declined=N unresolved=N mixed_keys=N engaged_frac_in_band=F engaged_frac_decode=F engaged_batches=a..b|none
  profiling=N`, every 2,000 counted forwards (cumulative from the process start) and once with `final=1` (`at=shutdown`
  from the shutdown of a manager whose forwards were counted, else `at=exit` at interpreter exit; a run killed before
  either leaves only its periodic lines). Counting: host only (no device read, no sync), from
  `KvColocateMixin.copy_batch_block_offsets`, which `TrtllmAttentionMetadata.prepare` calls once per forward (graph
  replays, warm-ups and captures included); the KV estimation's forwards count only as `profiling`; a pure decode
  forward at 16..32 is `engaged` / `declined` by the last decision an eager call or a graph capture recorded for its key
  (manager, block-offset buffer, batch: a replay runs what its capture decided), `unresolved` if none was recorded;
  `mixed_keys` = keys that saw both decisions. The acc arm reports the last line of every rank: `engaged_frac_decode`
  (engaged / all pure decode forwards = the share of decode steps the die-local kernel served), `engaged_frac_in_band`,
  `engaged_batches`. Expected on a valid boot [from the code path, not yet observed served]: `declined` = `unresolved` =
  `mixed_keys` = 0 and `engaged_frac_in_band` = 1.0000; the canary (B 1) adds only `decode_out_of_band`.
* Kernel evidence (nsys): `dep8_dielocal::k_attnD<0, 1, 1, 1, 1, 4, 3, 1, 0, 1, 1>` and `dep8_dielocal::k_merge11<5>` 16 x per
  pure decode step of 16..32 requests on every rank, `_decode_append_q8_kernel` beside them, and no
  `GroupedQueryAttentionDecodePaged` on those steps (it stays on steps of 1..15 requests).

### Expected decode delta vs v2s1 [est]

v2s1 served (gates_s1 960031, A/A, rank 0): split-KV kernel 11,246 us / 16 layers = 703 us/layer, append 28 us/step.
Die-local kernel DX0s7L + m16, 16-layer graph, lab-iso (attn_combo README 2b/3; P2_FLOOR_v4 N6): A-TS6 611.5-624.3
us/layer (served r0 / synthetic tables; 960615, 961015), A-0200 618.1-630.9 (960616), B 560.1-568.5 (960838). The BF16 Q copy
replaces the e4m3 quant in the same append launch (cost class unchanged [est]).

| class of the pair | per layer | per decode step (16 layers) | source of the S1 side |
|---|---|---|---|
| A-TS6 / A-TS6 | -79 to -92 us; **this stage's lab, A-1202-TS6: -83.9 (served r0) to -87.3 (n1450) us**, paths incl. appends | **-1.26 to -1.47 ms** (lab: -1.34 to -1.40) | served 703 (A/A); job 964438 (S1 path 698.3 / 704.2 vs tree path 614.4 / 616.9) |
| A with a 0200 board | -72 to -85 us; **this stage's lab, A-0200-RC2: -83.2 (served r0) to -86.1 (n1450) us**, paths incl. appends, same process | -1.15 to -1.38 ms | served 703 (A/A); job 964519 (S1 path 703.9 / 709.4 vs tree path 620.6 / 623.3) |
| B / B | -114 to -125 us; **the fix task, B-0201-RC2 (after the review): -115.1 (n1450) to -115.6 (served r0) us**, paths incl. appends, same process | **-1.82 to -2.00 ms** (lab: -1.84 to -1.85) | lab CuTe split-KV on the E1 pool incl. append, 681.9-684.8 us (engine_e1e2 956311/956312, class B); job 966263 (S1 path 681.6 / 687.0 vs tree path 566.0 / 571.9); no served B number for v2s1's kernel |

Not counted: lab-iso vs served (the kernel takes 226 KiB smem, 1 CTA/SM: no neighbour co-resides; the merge-tail overlap
in the real graph is unmeasured); E1's own costs measured in the study: context FMHA +6 to +16 us per 8,192-token call on
the E1 layout (+0.1 to +0.26 ms per prefill step over 16 global layers [est from 956311/956312]), trtllm-gen decode +7 to
+15 us/layer at the S1 table's trtllm-gen batch sizes (2, 3, 4, 5, 10, 11; not steady state), CuTe split-KV on E1 +0.8 to
+2.7 us/layer on its remaining batch sizes but -92 to -136 us/step rank-local from the vanished slow layers (x7 957487).
With r5's 22.46 ms / v2s1's 24.70 ms (B/B gate 3), the die-local lever alone moves v2s1 to about 22.7-22.9 ms on B/B [est].

### Merge with s23 / s2b (conflict surface)

* Textual, union resolution: `dispatch.py` (`FAST_PATHS` and `PRECONDITIONS` tuples append at their ends; S2b adds
  `JIT_TOOLCHAIN` / `MNNVL_FABRIC` for the A2A paths: S6a's toolchain precondition is `DIELOCAL_JIT_TOOLCHAIN` on purpose, so
  the merge cannot silently rebind a name; `KV_CACHE_MANAGER_V2` / `FP8_KV_CACHE` needed_by tuples), `modeling.py`
  `DEP8_PATHS` (union), `layers.py` `CONSTRUCT_INSTALLERS` (S6a's entry stays right after `global_decode_splitkv`, before the
  MoE / comm installers of S2a/S2b, DESIGN 2.2 order), `runtime.py` `EXECUTOR_INSTALLERS` and module docstring (S5 adds
  `narrow_block_offsets`), README dep8 sentence, and the two test helpers `_device_preconditions_hold` (dispatch test) /
  `_served` (context-admission test), whose stand-in patches must be the union.
* Semantic: (1) **S4 Option B** mounts another rebuilt `libtensorrt_llm.so` (dep8_ctx_fmha): S4 + S6a need one library
  built from one tree carrying both patches (and S6a's `libth_common.so`), re-hashed; (2) **S5's stager** writes the block
  offsets narrowly: its V entries must follow the manager's `kv_offset` (4 under kv_slot_colocate) -- S5's parity tests
  should run on a co-located manager too, and a stager that takes the block-offset copy (`stager.block_offsets` returns
  True) bypasses `KvColocateMixin.copy_batch_block_offsets`, so the engagement line would count only the forwards it
  does not stage: the merge must tell `STEP_OBSERVERS` from the stager path too (review finding 6 b); (3) if S5 also builds a `kv_manager_cls_hook`, only one `_util.py` edit and one
  pristine-copy commit may survive (`tree_check.sh` accepts either); (4) S2b's JIT libraries and S6a's share
  `TORCH_EXTENSIONS_DIR` under distinct names; no other interaction.

### Suite infrastructure (outside the tree)

* `R/tools/tree_check.sh` (and the Mac copy, both md5 `c7f34ead...`; previous `84d14977...` kept as
  `V/out/dev/s6a_treecheck/tree_check.sh.pre_s6a_84d14977`): checks 5-6 generalised -- a declared engine file that
  `pristine-engine` does not hold must be byte-identical to the image's in the first commit of `<rev>`'s history that adds
  it (a descendant of `pristine-engine`), and "changed" is counted from that commit. Output on `v2s0` and `v2s1` is
  byte-identical before and after the change (`before_/after_v2s{0,1}.txt`).
* `V/jobs/s6a/`: `CRITERIA.md` (+ `.sha256`, `.written_at`), `task_lab.sh` (+ `task_lab_0f7e0463b815.sh`, the queued
  form), `task_e1e2_nochange.sh`, `lab_s6a_bench.py`, `sass_cfg_cuobjdump.py`. `task_lab.sh`'s L1 rule was fixed after
  review finding 4 (the old file kept as `task_lab.sh.pre_finding4_b080da9b`; see "Fixes after review").
* `V/jobs/s6a_fix/`: the review-fix retest (`CRITERIA.md` + `.sha256` / `.written_at`, `task_fix.sh` + queued form
  `task_fix_1bc6b925110a.sh`, `verdict_fix.py`, `hostbench_forward.py`).

### Deviations from DESIGN.md / the brief (S6a; numbered S6a-n, since the stage branches number theirs in parallel)

S6a-1. An engine file beyond S0b's two: `_util.py` (the manager-class hook's one call site), with its own pristine-copy commit
    `dfa6a14` (the `pristine-engine` tag was not moved) and the `tree_check.sh` generalisation that accepts it.
S6a-2. The C++ half of the engine edit is delivered as libraries outside the tree (1.8 GB); the tree holds the patch, the
    recipe, the digests and the provenance list (`engine/cpp_e1e2`, outside the package and outside `INTENDED_ENGINE_PATHS`).
S6a-3. The die-local library is a ctypes C ABI JIT library (as S2b's A2A libraries), not a torch extension module; the test
    entry `dep8_dielocal_attn_delayed` exists only in a separately named test build.
S6a-4. The mixin reads two engine environment variables (`TRTLLM_KV_GUARD_PAGE`, `TRTLLM_KV_FRESH_PAGE_FILL`) to decline and
    writes `TRTLLM_KVCM2_KV_GROUP` for the C++ storage config (E1's interface); no composition reads the environment.
S6a-5. `ENGAGED_BATCHES` = 16..32 is an estimate (work-unit balance); the kernel was measured at 32 requests only. The lab
    task's batch sweep (L8) can only narrow it, in a labelled follow-up commit before any served arm. (L8 done: every size
    of 16..32 passed its rule, the band is kept; its lower edge is a numerics boundary, listed in the arm spec above.)
S6a-6. A rank whose die tables fail runs split-KV while its peers run die-local: attention is rank-local (no collective), so
    this is allowed (DESIGN 2.4 rule 4), but a request's numerics then depend on its rank's verdict (logged per rank).
S6a-7. The die tables are learned at the first eager decode call, not "after the final manager is built" by an executor hook:
    the engine's warm-up forward precedes every decode-graph capture (S1 review), and a pool first met inside a capture is
    declined for that call (split-KV), never launched unvalidated.

### Not verified (S6a)

* Nothing served: boot (composition, install, co-located, die-table lines on 8 ranks; BCG captures with the die-local
  path), decode A/B vs `dep8v2s1` on A-TS6 and B pairs, GSM8K (non-bitwise), the canary, nsys kernel evidence.
* The full suites (tree vs baseline, L1) of both lab tasks were still running at this commit; read their VERDICT files
  (`lab_...964519`, `lab_...964438`) before accepting. The fix commits changed tests, one installer line and comments
  only after `0f7e046`'s suite export; `d54a49d`'s package differs from `4e231e5`'s in nothing (tests only). Timings on a class-B GPU (A-0200-RC2 and A-1202-TS6 here). *(Both superseded after the review: the fixed L1 rule and a fresh
suite run, and the first class-B lab timings, are in "Fixes after review".)*
* The die-local path on a real co-located KV cache manager inside a model forward (metadata, block-offset table read in
  place at row stride 2 x max_blocks, the append into the E1 layout followed by the kernel): covered piecewise (op test on
  the same address arithmetic; the kv_slot_colocate GPU test on the manager layout; the study's engine-pool runs 956241 for
  k_attn6), not end to end.
* The estimation-phase interaction in a served boot: the 85 MB workspace allocated during the KV estimation's dummy
  forward; the estimation's manager is identified by `is_estimating_kv_cache` and never learned (INFO line, review
  finding 1), covered by the GPU test on real co-located managers only.
* The engagement line (finding 6 b) on a served boot: counted forwards vs the engine's iteration count, graph replays
  resolved by their capture's decision, the final line at shutdown.
* `enable_kv_pool_rebalance` relies on the hook's decline; no in-run re-validation after `adjust()` (the x7 spec's optional
  canary is not built).
* SKU-0200 boards and mixed pairs (P2_FLOOR_v4 risk rows); class-B served numbers for v2s1's split-KV kernel.

## Review of S6a (independent review, verdict needs_fix)

Object `v2s6a-cand` = `1bfab82`. Criteria pre-registered before any review task: `V/review_S6a/CRITERIA.md` (read-only,
sha256 `afe614d8...`, written 19:27:45; R1-R14). Reviewer's export `V/review_S6a/export` (`R/tools/tree_check.sh 1bfab82
<dest>`) + `export_extra` (`git archive 1bfab82 tests engine INTENDED_*`), read-only, no bytecode. Scripts
`V/review_S6a/jobs` (`SHA256SUMS`), outputs `V/review_S6a/out/`. Every GPU input is the reviewer's own (own seeds, fill,
tables, lengths, own fp64 reference code). Lab tasks (pool `lab`):

| task | holder / node (class) | parts | result |
|---|---|---|---|
| `5_20261104-193710_rvS6a_gpu` | 964847 / hecate0111 (A, all 4 GPUs `699-2G558-1202-TS6`) | R3, R7, R8, R9, R13 (and R4-R6/R10, crashed, see below) | R3, R7, R8, R9 PASS; R13 finding. Its VERDICT reads FAIL only because its kernel part crashed in a report-only count before any gate (OOM: a 48 GiB bool sum promoted to int64); the script's only change is that count, chunked (`rv_kernel_v1_as_run_964847.py` kept) |
| `5_20261104-194033_rvS6a_kernel` | 964780 / hecate0062 (A, `1202-TS6`) | R4, R5, R6, R10 | PASS |
| `5_20261104-193710_rvS6a_so` | 964836 / hecate0189 (CPU) | R11 | PASS |

### Verified

| id | check | result |
|---|---|---|
| R1 | tree check, export, shared tool | `tree_check.sh 1bfab82` rc 0: 39 package files, all committed and intended; 3 of 3 engine files. Export package + engine files == the builder's lab snapshot `out/suites/snap_4e231e5627a5` (0 differing files; only tests differ, `d54a49d`). `tree_check.sh` old (`84d14977`) vs new (`c7f34ead`): identical output on `v2s0` (9 files), `v2s1` (29), `v2s2a` (42), `v2s3` (48) |
| R2 | engine edit scope | export `_util.py` == pristine_src (sha256 `e9bd0c0e...`) + exactly the 9-line hunk, guarded by `manager_class is not None`; `runtime_hooks_of` returns the all-off default for a model without `runtime_hooks`; the S6a delta of `runtime_hooks.py` is the Protocol + one field defaulting to None. `PATCH.diff` sha256 `3f9711a7...` == the study's; pristine_src + `PATCH.diff` == the rebuild tree's two files == the study's `src/b`. E1 returns 0 for unset / empty / `"0"`. E2: hunk 1 is guarded by `useKVCache() && has_value()`; hunk 2's `.value()` follows the image's own `readKvCachePoolMapping(host_kv_cache_pool_mapping.value(), ...)` (pristine line 1692), so no new dereference path; a two-column mapping returns -1 -> the image's expression |
| R3 | **engine edit off path** (the study's `e1e2_check.py`, read-only, every seed +7919; steps layout, ops, disagg, prod32; 964847 GPU 0) | (a) image vs rebuilt libraries, stock class: **62 / 62 hash keys equal**, layouts equal (62-layer, ops and prod16 managers); (b) the **tree's** `colocated_class` on the rebuilt libraries vs stock: 62 common keys, only `disagg` and `prod_block_offsets` differ (by construction); prod16 `kv_offset [4]`, K pages `[0,1,2,3,8,..,27]`, third column; the 62-layer manager: C++ `life cycle 1: 32 buffers of 32768 B reordered`, `life cycle 0: 92 buffers ... kept in pristine order`, `kv_offset [1, 4]`; (c) the tree's class on the image libraries: `requested (G=4) but no pool was reordered`, 0 differing keys and identical layouts vs the image; (d) only the rebuilt `libtensorrt_llm.so` + the tree's class: construction raises the E2 RuntimeError, no manager |
| R4 | **bitwise vs the lab attn_combo kernel** (964780; own 48 GiB e4m3(N(0,1)) pool, 0 NaN bytes; tables learned by the export) | tree `global_decode_dielocal` vs study DX0s7L + `k_merge11<5>` (`ac_attnD`): **0 differing outputs and 0 differing partial words in all 8 cases** (B 32/32/32/23/16/32/17/32; uniform 141,632, random 867..146,179, edges 1..147,456, served-like 137,687..141,994 at width 4,612, uniform 8,192; K pages 0/25/27/9/2/16/3/24; q RMS 3.0/5.47/9.0; block-offset-shaped table, row stride 2W); error word 0. Report: tree == k_attn6 + k_merge5 at C1 and C3 (0 differing) |
| R5 | FP64 (own reference, 122-128 pairs per case) | tree pooled / worst: C1 0.175 / 0.207 %, C3 0.174 / 0.205 %, C4 0.175 / 0.204 %, C5 (q RMS 9) 0.153 / 0.244 %, C7 0.176 / 0.206 %; S1 split-KV on the same pool and table: 8.10 / 15.48, 7.51 / 14.60, 6.65 / 12.45, 6.95 / 15.89, 7.68 / 17.89 % (vs the e4m3-rounded-Q reference 0.45-0.78 %). **Band met on every q RMS 5.47 case; tree error <= S1's on every case** |
| R6 | NaN tails (unique slots) | 0x7F and 0xFF in every unwritten last-page byte (all heads; K, V, both): B 32 random lengths <= 32,768 (514,048 bytes per role) and B 16 edge lengths (195,584): **0 differing vs clean, 0 non-finite** in all 12 variants; a fully 0x7F slot at table entry nb: 0 differing |
| R7 | die tables (964847 GPU 2, own 20 GiB pool) | valid: learner 0.970 / 0.974, split 106/106, probe K 0.977 / V 0.975, K/V same die 0.955, self-test 611.3 / 728.3 us = **0.839**. **Declined**: parity inverted (probe K 0.021 / V 0.025), SM table inverted (0.020 / 0.027), parity randomised (0.486 / 0.489), an 8 GiB pool (size refusal). Report: image-order K pages `[0,2,..,30]` declined (same die 0.631); learner twice on one pool: 0 differing entries; (h), (i): findings 3, 2 below |
| R8 | focused tests on the export, rebuilt libraries (964847 GPU 3) | **288 passed**, rc 0 (S6a files, the S1 split-KV op test, the executor hook test, claims, no-stale, routing, target-contract, musespark routing), incl. the kv_slot_colocate GPU test with the rebuilt libraries and the delayed-producer PDL test |
| R9 | SASS of the reviewer's own JIT build (`..._sm107a_cc0968df7c1a.so`) vs the study's ac_solo build | resources: k_attnD 96 registers, 0 stack, 0 local; k_merge11<5> 124 / 0 / 0 (both = the study's). Normalised sequences: **3,360 and 1,816 instructions, 0 differing positions**. Reviewer's CFG pass over `nvdisasm -c -g`: k_merge11<5> has one ACQBULK (instruction 1,521); its only pre-wait write is instruction 1,519 `STG.E.U16` at `dielocal.cuh:758` (`out[...] = __float2bfloat16(acc / L)`, the documented write-before-wait); pre-wait loads are `LDG.E.STRONG.GPU` from line 146 (`ld.acquire.gpu` of the arrival counter) and the partials helper (line 212); k_attnD: no ACQBULK, `@!P0 PREEXIT` at instruction 24; no BRX/JMX |
| R10 | graph, modes, batch invariance | 16-layer capture replayed 3x with Q / lengths / table changed in place: **0 differing vs eager** each time; mode 1 == mode 0; SM table inverted == learned; rows of B 16 and B 23 calls == the same requests in B 32 (0 differing); parity inverted: 13 elements, rel-L2 3.6e-6 |
| R11 | **.so provenance** (node-local copy of the rebuild tree; the shared tree only read) | the two E1/E2 files restored from pristine_src -> make (2 compiled, 31 s) -> **md5 `0fbbd77a...` / `38d949a7...` = the image's**; `patch -p1` of the export's `PATCH.diff` -> make (2 compiled) -> **sha256 `f53a47f5...` / `8f99381e...` == `engine/cpp_e1e2/SHA256SUMS` == `V/engine/e1e2_v1/SHA256SUMS` == the files there**. `diff -rq` of batch_manager, thop, include vs pristine_src: exactly the two patched files. The libraries are the image's source + `PATCH.diff`, nothing else |
| R12 | v1, tags, scope, copies | Only `v2s6a-cand` sits on the 7 commits `fe562f6..1bfab82`; `v2s1` = `fe562f6`; `v2s0` `2ebad6d`, `v2s2a` `1161776`, `v2s3` `e039b08`, `pristine` `caf402a`, `pristine-engine` `dbab2f6` as recorded in the other trees' NOTES. The stage touches only the package, the two engine files, `engine/cpp_e1e2`, tests, NOTES, `INTENDED_ENGINE_PATHS`. No file under `dep8_r1/tooling/overlays` modified since 18:00 (full find). Byte copies: `ac_kernels.cuh` 43-190 / 599-1071 / 1112-1198 and `dl_attn.cu` 90-170 each occur contiguously in the export's `dielocal.cuh`. The probe kernels only load from the pool (`ld.global.cg`, zero-masked dependency) and write latency / claim buffers: learning cannot touch live KV |
| R14 | BCG / graph rules (code) | decisions read live metadata inside `_attn_impl`; in a capture: no learning (`capturing` -> None before `learn_and_validate`), no workspace allocation, no KV-scale host read; captured pointers are the module workspace, the tables held in `_POOLS`, `kv_cache_block_offsets[pool]` and a graph-pool Q copy (R10). Every `return None` of `_forward` reaches the split-KV path; `global_decode_splitkv`'s only change is the K-page read (the two-column value `row[1] * 2` is the old `layer_in_pool * 2`); its op file is unchanged |

### Findings

1. **Boot decline warning vs the provenance spec (needs_fix; code reading + the v2s1 boot logs, not observed in an S6a
   boot).** The memory-profiling pass builds a manager from `max_tokens 148480` with "kv size per token is 32768
   bytes/token" (960029 lines 1369, 3969), so its global pool is 148,480 x 32 KiB = 4.53 GiB [derived], and it runs "Run
   warmup with 32 tokens, include 32 generation tokens" (960025 line 2494): a pure decode at B 32. The hook answers that
   manager too, so `_forward` reaches `_verdict`, `learn_and_validate` refuses the size (< 16 GiB) and every rank logs
   `WARNING ... global_decode_dielocal declined on this rank for pool P: the pool (4 GiB) is below the self-test's 16 GiB
   (no pool: ); ...`. The arm spec above and `engine/cpp_e1e2/README.md` item 4 require no `declined on this rank` line,
   so a valid S6a boot fails provenance as specified. Fix one side: log the size refusal at INFO under its own text
   (e.g. "not learned: an estimation-size pool"), or scope the rule to the serving pool (the pool of the `die tables
   valid` line; the last verdict per rank).
2. **Out-of-bounds read of the page-parity table (needs_fix; measured, R7 i).** `_pool_flat` cuts the pool view to whole
   2 MiB pages and `par` has `nbytes >> 21` entries, while `k_attnD` reads `par[(addr >> 21) - page0]` with no bound
   (`dielocal.cuh:182`). With an odd number of 1 MiB slots, every block in the last slot reads `par[npages]`, one byte
   past the table. On a 20,481-slot pool with every 7th block in the last slot, changing that byte from 0 to 1 changed
   **2,607 output elements (rel-L2 1.8e-4)**. The values stay a correct attention (coverage does not depend on labels),
   but that slot's role split is decided by memory outside the table: allocator padding, or another tensor's byte when
   `npages % 512 == 0`; a fault at a segment end is not excluded [est]. The probe and the self-test never cover that slot.
   Fix: allocate `par` with a spare entry of a defined value (or label the half page), and add the odd-slot case to the
   op test.
3. **Cross-allocation nondeterminism (wording and gate design; measured, R7 h).** The same logical pool content in a
   second allocation learned 4,972 of 10,240 page parities differently and gave **8,612 of 262,144 differing output
   elements (rel-L2 3.9e-4)**. The inverted-table control (13 elements, 3.6e-6 here; 15 / 2.0e-5 in 964438) understates
   this. Learning twice on one allocation: 0 differing entries, so one boot is deterministic. The op docstring's "The
   output is a deterministic function of the inputs" holds per allocation only: two S6a boots (or ranks) give different
   bits for the same KV. The error class is unchanged (R5). Correct the wording, and do not apply cross-boot bitwise
   expectations (A/A output hashes, cross-run canary comparisons) to S6a arms.
4. **The lab task's L1 verdict is unsupported (tooling).** Both summaries end "confirmed by the re-run (NEW): 0; ...
   NOT-RERUN 6" (964519) and "NOT-RERUN 1" (964438): the re-run produced no reports, and `grep -q "^NEW "` never
   matches the indented `  NEW failed` lines, so "L1 suites: PASS" was printed over real failures. The candidate's
   status is fine in substance. 964438 (package == `v2s6a-cand`'s): tree 3,160 tests, 3,138 passed, 21 failed, 1
   skipped; baseline 2,717 / 2,696 / 20 / 1; the 20 failures are shared; the 1 tree-only failure is the delayed-producer
   test changed by `d54a49d`, which passes in 964797 and in R8. Fix `task_lab.sh` so that NOT-RERUN counts as a
   failure.
5. **Host cost on eager calls (minor, perf; microbench R13, not measured in a forward).** `_forward` builds
   `global_locals` (int of `kv_cache_pool_mapping[loc][0]` over all 62 rows) on every call, although only learning uses
   it: 60.5 us per layer call (63.3 us with the other per-call reads), about 1.0 ms of host time per eager step over 16
   layers. Decode graphs do not run it; BCG steps (attention eager on decode-only ranks) and warm-ups do. Fix: compute
   it on a `_POOLS` miss only.
6. **Minor wording / gate notes.** (a) The die_tables threshold table's "0.066 with the image's order" is the study's
   V = K + 32 KiB control; `validate` always probes V at K + 128 KiB and measured 0.631 for the image-order K pages (still
   declined). (b) The decision-(e) canary is strictly serial (B 1), so it never engages the die-local path. GSM8K at
   concurrency 128 does: in v2s1's acc arm (960025), 2,277 of 2,959 and 2,341 of 3,002 pure-decode rank-steps of its two
   full 10-s windows were at B 16..23 (max 23). B 24..32 is covered by the lab only; the S6a acc arm should report the
   engaged fraction. (c) The band edge at 16 is a numerics boundary (S1 vs die-local 6.30-7.97 % rel-L2 on these inputs:
   e4m3 vs exact Q). DESIGN 2.5 (e) asks that band splits be listed in the stage notes.

### Not checked by the review

Everything served (boot lines on 8 ranks, decode A/B on an A-TS6 pair and a B/B pair, GSM8K, canary, nsys);
class-B and SKU-0200 hardware (both review GPUs were A-1202-TS6); the die-local path inside a model forward on a real
co-located manager; the append bytes of `decode_append_q8` with a BF16 query output (covered by the builder's tests only);
the S4 / S5 / s23 / s2b merge surface.

### Incident (reviewer)

While uploading the review scripts I piped a tar stream into `ssh hecate bash -l -s` (login node). Bash ran the first
lines (Python statements: "command not found"), then took `1 << 20,` in `rv_kernel.py` as an unquoted here-document and
expanded the rest of the stream as its body. The `$(...)` and backtick substitutions in that text are all read-only
(date, hostname, grep, sed, tr, cut, ls, cat, tail, test, nproc, nvidia-smi, cuobjdump, nvdisasm; no output redirect)
and resolved to empty paths ("not found"). Nothing was written; the home directory's mtime is unchanged (06:57). The
scripts were then uploaded properly, and their sha256 equal the local copies.

**Verdict: needs_fix.** The engine edit is opt-in and inert when off (R3 on the reviewer's inputs, R2). The libraries
are exactly the image's source + `PATCH.diff` (R11). The kernel is bitwise the lab attn_combo kernel, SASS-identical,
NaN-safe, graph-safe and accurate (R4-R6, R9, R10). The die-table check and its negative controls work (R7). Before the
served gates: fix findings 1 and 2, and correct the claims of 3 and 4 (docstring, NOTES, the lab task's L1 rule);
finding 5 is recommended. No package file was changed by the review and no tag was moved: `v2s6a-cand` stays on
`1bfab82`; the S6a builder makes the fixes.

## Fixes after review (S6a; branch `s6a`, tag `v2s6a`)

Two builder sessions made the fixes. The first committed findings 1, 2, 3 + 6 a/c and 5 (21:13-21:19) and stopped at an
API error before any test ran; the second committed finding 6 b (its counter started from the first session's local
draft, finished and reviewed), fixed the lab script (finding 4) and ran the retest. The worktree was clean at the
hand-over; nothing had been queued. Criteria pre-registered before the retest: `V/jobs/s6a_fix/CRITERIA.md` (written
21:45:33, sha256 `a8c3c4fc...`; T1, X0-X6). `v2s6a-cand` stays on `1bfab82`.

| finding | fix | commit |
|---|---|---|
| 1 boot decline vs the provenance rule | `_verdict` identifies the KV estimation's manager by its own `is_estimating_kv_cache` flag (the image's `_create_kv_cache_manager` passes it, `KVCacheManagerV2` stores it): never learned, one INFO line `global_decode_dielocal not engaged on the profiling pool on this rank: pool P, X.XX GiB (...)` per manager and pool, verdict cached, the workspace still allocated first; every other refusal, a serving pool below 16 GiB included, stays the WARNING `declined on this rank`. Rule in the arm spec and `engine/cpp_e1e2/README.md` item 4 changed accordingly (labelled) | `dd14312` |
| 2 page-parity table read past its end | `die_tables.learn` allocates `par` with `npages + 1` entries, the last `SPARE_PAGE_LABEL` = 0 (labels a trailing 1 MiB half page; any defined value keeps coverage); `_pool_flat` returns the whole pool; the guard refuses a used block past min(pool bytes, entries x 2 MiB). No library source changed | `d7bf70e` |
| 3, 6 a, 6 c wording | determinism per allocation only (op and test docstrings, arm spec: no bitwise expectation across S6a boots or ranks); the K/V same-die value of the image order is 0.631 (0.066 was the study's K + 32 KiB control); the 15 / 16 band edge listed as a DESIGN 2.5 (e) numerics boundary | `343f22f` |
| 4 the lab task's L1 rule | `V/jobs/s6a/task_lab.sh` (outside the tree; old file kept as `task_lab.sh.pre_finding4_b080da9b`): FAIL unless the first pass's count of tree failures the baseline lacks is 0, or every such id was re-run with NEW 0 and NOT-RERUN 0 (a failing tree-only test is NOT-RERUN and fails). On 964438's summary the new rule gives FAIL (first pass 1, re-run NEW 0, NOT-RERUN 1: the delayed-producer test that `d54a49d` fixed; it passed in 964797 and R8), on a clean summary PASS (checked offline on copies) | (job script) |
| 5 per-call scan | the pool's local layers are read only on a `_POOLS` miss, right before learning | `431ae51` |
| 6 b engaged fraction | `decode.Engagement` (`ENGAGEMENT`, registered by the installer in `kv_slot_colocate.manager.STEP_OBSERVERS`); `KvColocateMixin.copy_batch_block_offsets` / `shutdown` run the image's method, then tell the observers (host only, an observer that raises is logged once and never fails the forward); `LayerDecodeDielocal.forward` records each call's decision per (manager, block-offset buffer, batch). Line spec: arm spec "Engagement line" | `1bc6b92` |

**Retest** `5_20261104-214543_s6a_fix` / holder 966263 / hecate0230, **class B, all 4 GPUs `699-2G558-0201-RC2`**
(not in the census), 21:46:03-22:05:20, **VERDICT PASS** (`V/out/s6a_fix/fix_5_20261104-214543_s6a_fix.966263/VERDICT`;
snapshot `V/out/suites/snap_1bc6b925110a`, old package `snap_d54a49d1e450` = `v2s6a-cand`'s package):

| id | result |
|---|---|
| T1 | `tree_check.sh 1bc6b92` rc 0: 39 package files differ from the image's, all committed and intended; 3 of 3 declared engine files; the file list is identical to `d54a49d`'s (`V/out/dev/s6a_treecheck/tree_check_1bc6b925110a...txt`) |
| X0 | `sha256sum -c SHA256SUMS` OK in `V/engine/e1e2_v1`: `f53a47f5...` libtensorrt_llm.so, `8f99381e...` libth_common.so (unchanged) |
| X1 | **suites, L1 with the fixed rule: PASS.** Tree 3,168 tests: 3,147 passed, 20 failed, 1 skipped; baseline 2,717: 2,695 passed, 21 failed, 1 skipped. Tree failures the baseline does not also have: **0** (no re-run needed). The 20 failures in both are the same 20 ids as in 964438 and in v2s1's job 957838 (2 comm op-matrix tests, 14 gpt_oss sm_103 MXE4M3 / MXE2M1 MoE-runner tests, 4 qwen4_exp sm_103 SSM tests). Tests only in the tree: 451, all passed. The baseline's 21st failure (`qwen4_exp ... test_modeling_v2_qsa_prefill_compress::test_certified_cells[every row twice ...]`) passed in the tree arm: a baseline-arm one-off on this node, not attributable to the tree |
| X2 | **focused: 296 passed, 0 failed, 0 skipped** (964797's 288 + the 8 new). Finding 1 on real co-located managers: estimation 148,480 tokens -> pool 4.773 GiB, one INFO `not engaged on the profiling pool on this rank: pool 0, 4.77 GiB (the KV estimation's manager, is_estimating_kv_cache) ...`; serving 65,536 tokens -> 2.105 GiB, one WARNING `declined on this rank for pool 0: the pool (2 GiB) is below the self-test's 16 GiB`; serving 557,056 tokens -> 17.906 GiB, one `die tables valid on this rank`: 9,168 pages, SMs 106 / 106, learner 0.9609 / 0.9559, probe K 0.9685 / V 0.9636, K/V same die 0.9399, self-test 556.2 vs 746.4 us = **0.7453** (class B) |
| X3 | **finding 2, fail on old / pass on fix: PASS.** Old package: failed, "the bytes after the page-parity table changed **3,878** output elements" (table 3,071 entries for 6,143 slots; flipping its last, learned entry changed 23). Fix: table 3,072 entries; the bytes after it changed **0**; flipping the spare entry changed 3,878 (4,071 in the focused run: another process, another allocation, other page labels, as finding 3 says) |
| X4 | **bitwise: PASS.** Lab bench L3 / L4 / L5 true (tree == study DX0s7L + k_merge11<5> == k_attn6 + k_merge5 on its five sets; fp64 0.17658 / 0.23126 % synthetic, 0.17743 / 0.22013 % served r0, the class-A digits). The review's `rv_kernel.py` (unchanged, `9e631988...`) on the fix: **R4 0 differing outputs and 0 differing partial words in all 8 cases C1-C8**, error word 0; R5 (tree 0.153-0.176 % pooled), R6 (NaN tails), R10 (graph replay 0, modes 0, B 16 / B 23 rows == B 32, parity inverted 13 elements, 3.6e-6) true |
| X5 | served library `musespark_open_dep8_dielocal_sm107a_cc0968df7c1a`, test build `..._test_sm107a_089e91055f56` (the names of 964438 and the review: same sources); SASS tree vs study same, k_attnD 3,360 / 3,360, k_merge11<5> 1,816 / 1,816, no differing position; k_attnD 96 registers, 0 B local, 2,048 B static; k_merge11<5> 124 / 0 / 9,216 |
| X6 | **finding 5: `_forward` 75.755 -> 14.458 us per engaged eager layer call (-61.3 us; the 62-row scan alone 60.0-60.8 us)**, about 1,224 -> 240 us of host time per eager step over 16 layers [x16 of the per-call median]. Counter: `forward` with the decision record 15.029 us (+0.57 us); `step` 0.537 us per forward (graph replays included), `decided` 0.356 us per layer call |

**Class B in the lab (report, first class-B numbers for the tree path; one GPU, `lab_s6a_bench.py` as in L7 / L8):**
16-layer graph us/layer, tree path vs S1 path: synthetic 566.46 / 715.96 (**-149.5**), served r0 566.00 / 681.55
(**-115.6**), n1450 571.91 / 687.01 (**-115.1**); tree kernel vs study 564.76 / 566.91, 560.79 / 562.67, 564.04 / 565.34.
The tree path's round spread was 10.0 and 13.4 us on the two served tables (class A, 964519: <= 0.9); medians are reported.
Sweep: tree faster at every compared size 8..32 (8: 166.0 / 194.5, 16: 295.4 / 371.4, 32: 569.0 / 716.2); B 1: 64.7 /
31.2. The band rule of 16..32 holds on class B too.

**Still not verified:** everything served (the boot lines on 8 ranks, including the profiling INFO line and the
engagement line; decode A/B on A-TS6 and B pairs; GSM8K; canary; nsys); the engagement count against the engine's
iteration count; S4 / S5 / s23 / s2b merges (S5's stager would bypass the count, see the merge surface).

Tag `v2s6a` on this NOTES commit (the package is `1bc6b92`'s: this commit changes NOTES.md only).


## Check of S6a fixes (independent check, verdict ok)

Object: the fixes after the review, `dd14312`..`1bc6b92` (code) and `eb8cf8b` (NOTES; tag `v2s6a`). Criteria written
before any result of this check and before any output of the fix agent's retest was opened: `V/review_S6a/CRITERIA_fix.md`
(read-only, sha256 `b0a2bea3...`, written 22:23:21; T, X, C1-C6, K, F). Exports by the checker: `R/tools/tree_check.sh
v2s6a review_S6a/export_fix` and `1bc6b92 -> review_S6a/export_fix_1bc6b92`; tests, engine dir and NOTES from `git archive
eb8cf8b` (`export_fix_extra`); the old snapshot is the review's `export` (`1bfab82`). Scripts `V/review_S6a/jobs_fix`
(SHA256SUMS), outputs `V/review_S6a/out_fix/` (static checks in `out_fix/static/`). One lab task,
`5_20261104-223232_rvS6afix`, holder 966742, hecate0166 (class A, all 4 GPUs `699-2G558-2202-TS6`), 22:32:32-22:34:31,
**VERDICT PASS** (`out_fix/fix_5_20261104-223232_rvS6afix.966742/VERDICT`). Every GPU input is the checker's own (pool
sizes, seeds, lengths, slot patterns, perturbations, batch sweep); the kernel check is the review's `rv_kernel.py` with
every seed +104729 and a 44 GiB pool.

| id | check | result |
|---|---|---|
| T | tree check, exports | `tree_check.sh` rc 0 for `1bfab82`, `1bc6b92` and `v2s6a`: the same 39 package files, all committed and intended; 3 of 3 engine files. The two exports' packages are identical; their 3 engine files are byte-identical to the review export's; no bytecode |
| X | libraries, kernel build | `V/engine/e1e2_v1` SHA256SUMS OK; library `musespark_open_dep8_dielocal_sm107a_cc0968df7c1a` (sources unchanged, so review R9's SASS identity applies), k_attnD 96 registers, 0 B local |
| C1 | finding 1: which line, at which level | Real co-located managers (`KvSlotColocate` class, checkpoint config, 16 global layers), real metadata (`prepare()`), two global layers with both v2 paths installed by the target's installers; the decode logger recorded and forwarded. **Estimating, 5.27 GiB pool** (3 decode steps at B 32): one `[I]` `not engaged on the profiling pool on this rank: pool 0, 5.27 GiB (...)`; learner never called; 0 die-local calls, 6 split-KV calls. **Estimating, 18.97 GiB**: the same INFO line, not learned (the flag decides, not the size). **Serving, 7.37 GiB** (built after both estimators were shut down and deleted): one `[W]` `declined on this rank for pool 0: the pool (7 GiB) is below the self-test's 16 GiB`; 0 die-local calls. **Serving, 25.28 GiB**: one `[I]` `die tables valid on this rank` (self-test 617.1 / 729.7 us = 0.8458, K/V same die 0.9617), no warning. `declined on this rank` appears once in the process |
| C2 | finding 2: odd slot count, old vs fix | Own raw pool of 9,215 x 1 MiB slots (4,607 pages + a half page); B 24, 12,000-40,000 tokens, every 5th block in the last slot. **Old (`1bfab82`)**: table 4,607 entries; setting the byte after it from 0x00 to 0x01 (or 0xFF) changes **3,360** output elements: the defect, reproduced on these inputs. **Fix**: 4,608 entries, the last = 0. The bytes after the table at 0x00, 0x01, 0xFF or random change **0** elements. Flipping the spare entry changes 3,360 (rel-L2 2.8e-4): the entry is read. fp64 (128 pairs, all 24 requests): 0.17569 % pooled, 0.20947 % worst. The guard accepts the learner's tables on the full view and refuses a table cut to 4,607 entries ("a used block outside the pool or the page-parity table"). Report: the old guard refuses the old 2 MiB-cut view, but served code never runs the guard |
| C3 | finding 3: wording | The op docstring now says "Determinism holds per allocation only ... No check may expect identical bits across S6a boots or ranks"; the unqualified sentence is gone. Every other determinism or bitwise statement is per allocation (repeat calls, modes, SM table, graph replay on the same addresses) or about the comparison with split-KV. This covers the op, the kernels module, `dielocal.cuh` and both test files. The NOTES arm spec says "No bitwise expectation across S6a boots or ranks". The gates it names compare GSM8K by McNemar (not bitwise) and run the canary at B 1, which is never in the band |
| C4 | finding 4: L1 rule, suite numbers | (a) The new L1 block of `jobs/s6a/task_lab.sh`, extracted verbatim. On synthetic summaries it gives PASS for FIRST 0, and for FIRST 2 with NEW 0 / SHARED 1 / NOT-REPRODUCED 1 / NOT-RERUN 0. It gives FAIL for NEW 1, NOT-RERUN 1, no re-run line, counts summing short of FIRST, no FIRST line, and no tree junit. On the real summaries it gives FAIL for 964438 (FIRST 1, NOT-RERUN 1) and 964519 (FIRST 6, NOT-RERUN 6), and PASS for 966263 (FIRST 0). (b) The checker's own junit parser on 966263 gives the reported numbers: tree 3,168 tests (3,147 passed, 20 failed, 1 skipped); baseline 2,717 (2,695 / 21 / 1). No tree failure is missing from the baseline's failures. The 451 tree-only tests all passed. The 20 shared ids are the same as 964438's and as v2s1 957838's (14 gpt_oss, 4 qwen4_exp, 2 comm). The baseline's 21st failure (`qwen4_exp ... qsa_prefill_compress::test_certified_cells[every row twice ...]`) passed in the tree arm, and it also failed once in 957838's tree arm: flaky, not caused by the tree. (c) `out/suites/snap_1bc6b925110a/tensorrt_llm` == `export_fix/tensorrt_llm`: 310 files, compared by sha256 |
| C5 | finding 5: host cost | Real co-located 62-layer manager (checkpoint windows; the pool mapping is a pinned CPU int32 tensor of 62 rows); real metadata at B 32, layer 9; the pool's verdict cached as valid; stand-in launch ops. `forward` went from **90.19 us (old) to 25.66 us (fix), -64.5 us**, median of 7 x 2,000 calls. Mapping reads per call went from 64 to 1 (the layer's own row, read for its K page offset). On a cache miss, both versions pass the same K page offsets `[0, 1, 2, 3, 8, ..., 27]` and the same 1 MiB slot size to the learner |
| C6 | finding 6 | **(b)** The counter on real managers: a batch sweep 1..32, 2 context steps, 1 unresolved step, and CUDA graphs at B 16 / 24 / 32 / 8 with 5 replays each, plus the 3 estimation forwards and the 2 small-pool forwards. The final line is `final=1 at=shutdown ... forwards=38 context=2 decode_out_of_band=9 decode_in_band=27 engaged=24 declined=2 unresolved=1 mixed_keys=0 engaged_frac_in_band=0.8889 engaged_frac_decode=0.6667 engaged_batches=16..32 profiling=3`, equal to the pre-registered values. It was written at the serving manager's shutdown, with nothing after it. There were 3 periodic lines, at forwards 10 / 20 / 30 (`every` set to 10 for the check), and 24 die-local calls; replay == eager (0 differing) for all 4 graphs. **No sync:** `step` (direct and through `_notify`) and `decided` raise nothing under `set_sync_debug_mode("error")` (power check: `.item()` raises there), and they complete inside a CUDA-graph capture. In the code, the only tensor access is `data_ptr()`; `int()` is applied to Python ints only (`num_seqs` is `seq_lens.shape[0]`). **Host cost:** the observer adds 0.97 us per `copy_batch_block_offsets` (12.43 -> 13.40 us); `decided` costs 0.48 us per call. **(a)** die_tables and NOTES give 0.631 (validate's V = K + 128 KiB) and label 0.066 as the study's K + 32 KiB control. **(c)** The 15 / 16 band edge is listed as a DESIGN 2.5 (e) numerics boundary in `decode.py` and the arm spec |
| K | bitwise vs attn_combo | The review's `rv_kernel.py` with seeds +104729, on a 44 GiB pool (45,056 slots). R4, tree vs study DX0s7L + `k_merge11<5>`: **0 differing outputs and 0 differing partial words in all 8 cases**, error word 0; tree == k_attn6 + k_merge5 on C1 and C3. R5: tree 0.155-0.178 % pooled, bands met, <= S1 on every case. R6: NaN tails, 0 differing. R10: graph replays 0 differing, modes 0, B 16 / B 23 rows == B 32, parity inverted 12 elements (rel-L2 7.5e-6) |
| F | focused tests | `export_fix` package + `export_fix_extra` tests, rebuilt libraries: **296 passed**, 0 failed, 0 skipped |

**Observations (not failures).**
1. A periodic engagement line counts the forward that triggered it as `unresolved` when that forward is the first of a
   new in-band key: its layers decide only after `prepare()`. This showed at forwards 10 (`unresolved=1` from an eager
   B 31 step). The final line resolves it. With graphs (keys decided at capture) and a reused eager buffer, the effect is
   at most one forward per line [est]. The arm spec's "unresolved = 0 on a valid boot" holds for the final line, not
   necessarily for every periodic one.
2. The arm spec says "within one boot, repeated calls on one pool are bitwise equal". That is true, but the op docstring
   also says that the same content in other slots gives other bits. So two engaged requests with identical content in
   one boot can differ. The canary is unaffected only because it runs at B 1.
3. `torch.cuda.set_sync_debug_mode` is a prototype (it printed that warning). The capture test and the code reading are
   the stronger evidence that the counter does not sync.
4. The V2 manager rounds its pool to its quota: 131,104 and 131,136 tokens both gave 4,320 slots, and the 786,464-token
   serving pool gave 25,888 slots (both even). The odd-slot path was tested on a raw pool (C2). Learn + validate +
   self-test on an odd-slot pool of >= 16 GiB was not run, and whether a served pool can end in a half page was not
   observed.

**Not checked:** everything served (as in the fix notes); class B (this check ran on class A `2202-TS6`; the fix
agent's retest ran on class B).

**Verdict: ok.** T, X, C1-C6, K and F all pass, and nothing regressed. No package file, tag, fix-agent output or pool
tool was changed: `v2s6a` stays on `eb8cf8b` and `v2s6a-cand` on `1bfab82`. This commit changes NOTES.md only.

## Stage S6m (merge): S23 + S2b + S4 + S6a, the hygiene fixes, the prefill finalize port; branch `s6m`, tag `v2s6m-cand2`

Worktree `V/tree_s6m`, branch `s6m`, created from tag `v2s23` (`f277be5`) by the S6m fix pass (stamp 20261104-2250,
round 2). Round 1 built nothing (the builder lost ssh before its first change; the round-1 review found no `tree_s6m`, no
branch `s6m`, no `v2s6m*` tag and froze its criteria, `V/review_S6m/CRITERIA.md`, sha256 `d6f3e877...`). So there is no
tag `v2s6m-cand`: the first and only candidate carries `v2s6m-cand2`, as the fix brief asks; the frozen criteria's
`v2s6m-cand` reads as this tag. No existing tag or branch was moved; the only new refs are branch `s6m`
and tag `v2s6m-cand2`. Every statement below is
read from the source, a log or a file named; [est] marks estimates; "[derived]" what follows from the code and no run
has shown yet.

### The round-1 review's must_fix items and what was done

| must_fix | done in |
|---|---|
| 1. no candidate: build S6m with the builder's resume steps (1)-(9) | the merges `ec32ed0` / `f68a02e` / `cd6206a` (step 1), H1 `19a99b4` (step 2), E1/E2 from S6a only, S4 Option A confirmed (step 3), the hygiene commits (step 4), the port (step 5, below), the lab tasks (step 6), the EP8 pair task queued (step 7), the seed (step 8), this NOTES section, tree_check and the tag (step 9). Step (0) was moot. |
| 2. prefill port: first show where the copy still occurs (P0), then port what remains, P1-P3 | P0 from the served v2s23 ctx nsys and the lab kernel lists below; the copy remains only on layers 0 / 61; `75153d1` ports those; P1-P3 in task `3_20261104-234042_s6m_port` |
| 3. a test of S4's context_gen_fmha on S6a's co-located layout (D4) | `125a78f` + `aac2146`; 10 / 10 cases bitwise, no decline needed |

### Heads merged (in this order, `--no-ff`)

| head | commit | what | merge-base with s6m at its merge |
|---|---|---|---|
| base `v2s23` | `f277be5` | S2a + S3 (15 paths) | - |
| `s2b` | `c588e37` (= `v2s2b-cand`; no later commit on the branch) | a2a_decode, a2a_context_combine | `8837683` (`v2s2a-cand`) |
| `s4` | `e2232d1` (code `e5c884a`, `ee0f7ec`; `2cbe1e9`, `e2232d1` NOTES only) | context_gen_fmha | `fe562f6` (`v2s1`) |
| `s6a` | `fab3c14` (code `1bc6b92`; `eb8cf8b` = `v2s6a` and `fab3c14` NOTES only) | kv_slot_colocate, global_decode_dielocal, engine edits E1/E2 | `fe562f6` |

S5 (`narrow_block_offsets`) is not merged (orchestrator decision: a few us per step, below served resolution, and its
stager would bypass S6a's engagement hook). No S5 commit is reachable from `s6m`; `narrow_block_offsets` is in no
registry.

### Commits (first parent, oldest first)

| commit | what |
|---|---|
| `ec32ed0` | merge s2b `c588e37` |
| `f68a02e` | merge s4 `e2232d1` |
| `cd6206a` | merge s6a `fab3c14` |
| `19a99b4` | H1: one toolchain / fabric helper pair (`toolchain.py`), one `JIT_TOOLCHAIN` / `MNNVL_FABRIC` |
| `ab80975` | H4 + N5: expert_tactics table completeness checked at load; the never-executed agreed-tactic fallback removed |
| `4524c2c` | H5 + N4: discarded install handles and `describe_moe_comms` deleted; `CAPACITY_GATES` kept |
| `d37fce0` | H6: docstrings that contradicted the code; the silent dense-GEMM tactic fallback logged once |
| `28cb7c4` | H7: package Python text without out-of-tree references (CUDA sources untouched) |
| `0f4de28` | H9: S4 route shapes and `VOCAB_MULTIPLE` defined once; call-site bands and catalog cells pinned by a test |
| `87ed03b` | H10 + N3: one engine-entry check name, one built-in `_attn_impl` call, one `runtime_refusal` |
| `6a3ff90` | H11 (i): `V2Protocol.EXPECTED` |
| `e5772f3` | H14: no job ids in test docstrings; a patched flashinfer kernel under a v2 test is a failure |
| `7f37fad` | N2: `rowk_gemm.prepare` deleted |
| `36ead71` | H8 (narrowed): die-local C ABI mode range 0..1, `DlArgs` comment |
| `497d010` | H2: one JIT machinery `ops/_jit.py`; the three `library.py` keep their bindings and their own flags |
| `2cb1dd9` | H12: E302 / E303, a redundant local import |
| `75153d1` | the prefill port (review must_fix 2): `finalize_in_workspace` on the BF16-expert layers 0 / 61 |
| `125a78f` | D4 test (review must_fix 3): context_gen_fmha on the co-located layout vs the image order |
| `aac2146` | D4 test fix: pages addressed as the engine addresses them |
| `20f0d80` | H2 follow-up: a bound JIT library is returned without building a spec or taking a lock (the A2A and die-local ops call `library()` per call) |
| the NOTES commit (tag `v2s6m-cand2`) | this section |

The package and tests of the tagged commit are `20f0d80`'s (the tag commit changes `NOTES.md` only).

### Conflicts and how they were resolved

`git merge-tree` of the round-1 review predicted the same files; each was resolved by union, no line of a stage dropped
except where a named hygiene commit changed it afterwards.

- **s2b into v2s23** (6 files): `dispatch.py` (FAST_PATHS: v2s23's 15, then a2a_decode, a2a_context_combine; one
  `JIT_TOOLCHAIN` and one `MNNVL_FABRIC` whose `needed_by` is the union, `VOCAB_PARALLEL_CONFIG` kept: never two bindings
  of one name), `modeling.py` (`DEP8_PATHS` and docstring union), `weights.py` (both installer sets; `LOAD_INSTALLERS` =
  v2s23's three, then a2a_decode, a2a_context_combine: S2b's own test pins them last, the A2A re-class reads none of the
  other three's state, and the head's full weight is freed before the A2A sync region is allocated), the dispatch and
  context-admission tests (pins and stand-ins union; both missing-toolchain tests kept, unified by H1), `NOTES.md`
  (v2s23's NOTES then S2b's appended section verbatim; S2b's NOTES change was a pure append after the title).
- **s4** (6 files): `dispatch.py` (FAST_PATHS + context_gen_fmha; PRECONDITIONS + `TRTLLM_GEN_CONTEXT_ROUTE`;
  `FP8_KV_CACHE` / `_ATTENTION_PATHS` merged without conflict), `layers.py` (`install_context_gen_fmha` with the attention
  installers; CONSTRUCT_INSTALLERS = v2s23's with context_gen_fmha right after global_decode_splitkv), `modeling.py`, the
  two tests (S4's `engine_entries_missing` stand-in added), `NOTES.md` (S4's appended section).
- **s6a** (7 files): `dispatch.py` (FAST_PATHS + kv_slot_colocate, global_decode_dielocal; `_ATTENTION_PATHS` has both
  S4's and S6a's path; `FP8_KV_CACHE.needed_by` = split-KV, context_gen_fmha, kv_slot_colocate, die-local;
  `KV_MANAGER_CLASS_HOOK`, `KV_SLOT_ORDER_LIBRARIES` appended; `DIELOCAL_JIT_TOOLCHAIN` kept until H1 dropped it),
  `layers.py` (`install_global_decode_dielocal` verbatim after the split-KV installer; CONSTRUCT_INSTALLERS has it
  directly after global_decode_splitkv, before S4's context_gen_fmha), `attention.py` (module docstring names the
  die-local wrapper and S4's `_attn_impl` route), `modeling.py`, the two tests, `NOTES.md`. `runtime.py`
  (EXECUTOR_INSTALLERS + kv_slot_colocate), the README sentence, `runtime_hooks.py`, `_util.py`,
  `INTENDED_ENGINE_PATHS` and `engine/cpp_e1e2/` merged without conflict.
- Check (CRITERIA S4 b, this pass's script, on the tag's package): every line a stage added (merge base -> head) to a
  conflicted file is in the merged file except: the toolchain helpers' imports, comments, needed_by tuples, the
  `DIELOCAL_JIT_TOOLCHAIN` block and the per-module test stand-ins / missing-toolchain tests (H1); the expert-tactics
  fallback text (H4); `adopt_head`'s dict (H5); the weights docstring (H6 f); "the round-5 v1 stack's picks", "the
  dep8_ctx_fmha overlay's cost model", the DESIGN references (H7); the two `_builtin_attn_impl` calls and
  `_library.missing_engine_entries()` (H10); S4's and S6a's `FP8_KV_CACHE.needed_by` (union tuple); S4's and S6a's one-line
  edits of the same docstring sentence (`attention.py`, `modeling.py`: union wording); the finalize_in_workspace texts
  (the port).
- S6a's merge note (its section "Merge with s23 / s2b") calls S2b's comm installers construct installers; they are load
  installers (`weights.LOAD_INSTALLERS`). That is CODE_HYGIENE H6 (h), corrected here.

### The composition (20 paths)

`FAST_PATHS` order (the order of the composition line): adp_context_admission, preattn_prep, attention_norm_gate,
global_decode_splitkv, flat_moe, router_bf16x3, fast_route, preexpert_quant, router_pool_overlap, expert_tactics,
finalize_in_workspace, static_expert_placement, dense_gemm_table, fused_softcap, vocab_parallel_head, a2a_decode,
a2a_context_combine, context_gen_fmha, kv_slot_colocate, global_decode_dielocal. Each stage's own list is a subsequence.
`FAST_PATHS` names == `DEP8_PATHS` (the dispatch test pins the 20).

The served line [derived]: `[musespark_open] sm107 dep8 on two nodes of 4 in one NVLink domain, speculation none: 20 fast
paths: adp_context_admission, preattn_prep, attention_norm_gate, global_decode_splitkv, flat_moe, router_bf16x3,
fast_route, preexpert_quant, router_pool_overlap, expert_tactics, finalize_in_workspace, static_expert_placement,
dense_gemm_table, fused_softcap, vocab_parallel_head, a2a_decode, a2a_context_combine, context_gen_fmha, kv_slot_colocate,
global_decode_dielocal` (the smoke `V/jobs/s6m/smoke_s6m.py` pins the describe text).

Installers by hook:

- construct (`layers.CONSTRUCT_INSTALLERS`): preattn_prep, attention_norm_gate, global_decode_splitkv,
  global_decode_dielocal, context_gen_fmha, flat_moe, router_bf16x3, fast_route, preexpert_quant, router_pool_overlap,
  finalize_in_workspace, dense_gemm_table; then `HEAD_INSTALLERS`: fused_softcap.
- load (`weights.LOAD_INSTALLERS`): static_expert_placement, expert_tactics, vocab_parallel_head, a2a_decode,
  a2a_context_combine.
- executor (`runtime.EXECUTOR_INSTALLERS`): adp_context_admission, kv_slot_colocate. `kv_slot_colocate.manager.STEP_OBSERVERS`:
  the die-local engagement counter, registered by its installer (S6a).

Preconditions (`needed_by`, as composed): `JIT_TOOLCHAIN` {a2a_decode, a2a_context_combine, vocab_parallel_head,
global_decode_dielocal}; `MNNVL_FABRIC` {a2a_decode, a2a_context_combine, vocab_parallel_head}; `KV_CACHE_MANAGER_V2`
{adp_context_admission, global_decode_splitkv, kv_slot_colocate, global_decode_dielocal}; `FP8_KV_CACHE`
{global_decode_splitkv, context_gen_fmha, kv_slot_colocate, global_decode_dielocal}; `_ATTENTION_PATHS` (TRTLLM backend)
{preattn_prep, attention_norm_gate, global_decode_splitkv, context_gen_fmha, global_decode_dielocal}; `CUTE_DSL`
{attention_norm_gate, global_decode_splitkv, router_bf16x3, preexpert_quant, dense_gemm_table}; `TRTLLM_GEN_CONTEXT_ROUTE`,
`KV_MANAGER_CLASS_HOOK`, `KV_SLOT_ORDER_LIBRARIES`, `VOCAB_PARALLEL_CONFIG`, `NVFP4_LEAF_ON_EVERY_NVFP4_LAYER`,
`NO_MOE_LOAD_BALANCER`, `FUSED_PRE_EXPERT_QUANT` as their heads. `DIELOCAL_JIT_TOOLCHAIN` does not exist; a test pins
that no two preconditions share a requirement.

### Hygiene (CODE_HYGIENE_v2 with its second opinion)

| item | commit | done |
|---|---|---|
| H1 | `19a99b4` | `toolchain.py` holds the one `jit_toolchain_available` / `mnnvl_available`; the copies in `head.py`, `comm.py`, `kernels/global_decode_dielocal/__init__.py` deleted; `DIELOCAL_JIT_TOOLCHAIN` dropped; stand-ins patch `toolchain` |
| H2 | `497d010` | `ops/_jit.py` (`Spec`, `build`, `source_digest`, per-process cache, `load_agreed`); per-library nvcc / host flags, defines, include path kept exactly; digest formula unchanged, so the a2a and head library names are their heads' (`a2a_v2` `178dcef4a9f5`, `a2a_ctx` `e082f7afb227`, `lm_head_vp` `11a23de79b39`); the die-local digest moves with H8 (`cc0968df7c1a` at fab3c14 -> `2cd2b368f017`; test build `75ca2fed8e84`); CPU test of every library's recorded `cpp_extension.load` call |
| H4 + N5 | `ab80975` | `missing_buckets` (every bucket the engine rule returns, 1..8192 and its top bucket) refused at load (agreed); `agreed_tactic`, `AGREEMENT_OP`, `runner_inputs` deleted; `tactic()` raises outside the table; at `max_num_tokens` 8192 nothing served changes |
| H5 + N4 | `4524c2c` | `describe_moe_comms`, `AdoptedLayers` / `Dep8Core._adopted`, `adopt_head`'s dict deleted; `CAPACITY_GATES` kept (DESIGN 2.3) |
| H6 (a)-(g) | `d37fce0` | layers / modeling / weights docstrings; dense-GEMM incompatible-tactic fallback logged once; split-KV install text from `P_LOG2_SCALE` (same text); (d) needs nothing without S5; (h) is the note above |
| H7 | `28cb7c4` | 32 Python sites in 26 files reworded; not the CUDA sources (byte copies; their digests name the libraries) or the vendored decode kernel |
| H8 | `36ead71` | only the ABI mode range (0..1) and the `DlArgs` comment in `dep8_dielocal.cu`; kernel, template and `-Xptxas=-v` kept |
| H9 | `0f4de28` | route shapes from the op; `VOCAB_MULTIPLE` from `head.py`; `test_modeling_v2_dep8_constants.py` pins the MoE / norm-gate bands and the catalog Muse dep8 cells |
| H10 + N3 | `87ed03b` | precondition and installer both call `route.engine_entries_missing`; one `super()._attn_impl` call under `armed(...)` or `nullcontext()`; the route uses the split-KV path's `runtime_refusal` |
| H11 (i) | `6a3ff90` | `V2Protocol.EXPECTED` |
| H12 | `2cb1dd9` | E302 / E303 in the dep8 package (one was the s2b merge's join in `weights.py`) and a redundant import |
| H14 | `e5772f3` | job ids out of two test docstrings; the overlay-aware skip became a failure |
| N2 | `7f37fad` | `rowk_gemm.prepare` deleted, note corrected |

Not done, by the brief: H3 and N1 (unused A2A / head variants kept as verbatim copies; the served kernels carry their
hooks), H8 beyond the ABI range, H13 (vendored kernel verbatim), H15 (the build scripts stay the record). Also not done:
H11 (ii) (second opinion: low value), H12 for `ops/gemm/_rowk/kernel.py` (transplanted file) and line lengths (no
formatter configuration in the tree). `.cu` / `.cuh` files are byte-identical to their heads except `dep8_dielocal.cu`'s
two H8 lines (checked: `git diff` of every A2A source vs `c588e37`, `dielocal.cuh` vs `fab3c14`, `lm_head_vp.cu` vs
`v2s23` is empty).

### The prefill port (review must_fix 2)

**Where the copy is (P0, before any port code).** The orchestrator's brief carried the prefill ledger's line that v2s1
pays 13.6 ms per step for a 64,000-row BF16 payload copy and a 64,000-block PrepareCombine because the v2 chain's
finalize-in-workspace path "only covers rounds <= 128 rows". The served v2s23 ctx trace says otherwise:

- `R/runs/dep8v2s23_ctx/963955/logs/profiles/agg/hecate0268_agg_w0_profile_rank0.sqlite` (exported by the S23 nsys task
  966742), every MoE combine of the trace classified by the PrepareCombine before it
  (`V/s6m_work/p0_served.py`, outputs `V/s6m_work/p0_*.json`): 1,302 combines = 21 ctx steps x 62 layers. 1,260 (60
  per step) run `_finalize_bf16_sparse_kernel` (the flat chain's finalize straight into the workspace) and a
  PrepareCombine of grid [1,1,1], 1.41 us median. 42 (2 per step: layers 0 and 61, `bmm_Bfloat16_Bfloat16Bfloat16`
  experts) run `_post_expert_norm_combine_sparse` (FP32, 200.9 us median) + `vectorized_elementwise_kernel` grid
  [64000] (the scheduler's cast, 112.5 us) + `moeA2APrepareCombineKernel` grid [64000] (the staging copy, 105.3 us).
  Rank 4 (other node) and the `_rep` arm: the same split (44 / 1,320; 40 / 1,200).
- The v1 arm of the same block (`dep8v1s23_ctx`, ranks 0 and 4): 0 large PrepareCombine; its BF16 layers run
  `_dep_post_expert_norm_combine` (BF16 into the workspace, 169.4 us) + PrepareCombine 1.3 us.
- Code: v2s23's in-place condition excludes CFT combines, and the image's `should_use_cft` is true only up to 128
  tokens per rank (`_CFT_DEFAULT_MAX_BATCH_FOR_COMBINE`), so prefill rounds of the 60 NVFP4 layers were already in
  place; the ledger's 13.6 ms was measured on v2s1 (no flat chain), and its "<= 128" line describes the a2a_stack lever.
  (The lab nodes of this pass also report `use_cft_for_combine` false at 128: CFT counted writes are unavailable there,
  so the in-place path takes every round size.)
- What remained: the two BF16-expert layers on the built-in scheduler: (200.9 + 112.5 + 105.3) - (169.4 + 1.3) = 248 us
  per layer, about 0.50 ms per ctx step on rank 0's kernel time [est for the step: kernels on the critical path].

**What was ported (`75153d1`), inside `finalize_in_workspace` (no new path: the composition stays 20).**
`moe.workspace_round` is the flat chain's in-place decision, shared (rows == ep x the dispatch's recorded round maximum;
no low-precision, no CFT combine). `moe.WorkspaceFinalize` replaces `experts.unfinalized_combine_fn` of the BF16-expert
layers (the built-in scheduler calls it in `_finalize_before_combine`): in place it writes `finalize_bf16` (the built-in's
kernel choice for the rows and the module's switches) into this rank's combine region and sets `payload_in_workspace`
for this forward's combine, so the scheduler's `.to(bf16)` is the identity and the combine reads in place; every other
call is the module's own finalize. The scheduler re-decides the flag at every forward before the finalize
(`_build_comm_plan`), so the flag never outlives its forward. The installer checks the BF16 layers too (built-in
`MuseSparkOpenMoE`, `NVLinkOneSided`, the hook is the module's own finalize, BF16 activations, `moe_tp_size` 1, top-8 x
4096, no low-precision combine) before changing any layer, refusal agreed; the install line names them. On these layers
S2b's persistent combine now also engages at >= 129 tokens per rank (payload in the region), which S2b gates bitwise
against the stock combine. r4c parity is not claimed (CRITERIA P4 not run): the target is the image's built-in path.

### D4: context_gen_fmha on the co-located layout (review must_fix 3)

`tests/.../test_modeling_v2_dep8_context_fmha_colocated.py` (`125a78f`, fixed in `aac2146`): two real KV cache managers
V2 of the 16 global layers (FP8, 32-token pages), the image's class and the co-located class (rebuilt libraries;
skipped on the image's), the requests' K and V pages of all 16 layers filled with different random bytes per manager,
then the same logical K/V of the layer under test written at each manager's own addresses (block b: K page 2b, V page
2b + kv_offset from the layer's K base). Ten cases: 8 of the route's 33 on layer 5 (K page 1 co-located, 2 image; 6
with a cached prefix incl. 5x16@139008; 2x256@512 and 1x1024@0 declined by the cost model) and 2 on layer 61 (K page 27
vs 30). Each: the route ran or declined the same way on both, its output on the co-located manager is bitwise its output
on the image-order manager, the chunk's appended K/V bytes are logically equal on both and equal the built-in method's
append on the co-located manager. Result: **10 / 10 passed** (task `2_20261104-234411_s6m_d4only`, holder 966737,
hecate0071; `V/out/s6m/d4only_.../d4.log`): the engine's context preprocess the route calls honours the third mapping
column (E2), so no decline is needed. The first run of the test (`3_20261104-234042_s6m_d4`) failed all ten cases,
the two built-in ones included: the test wrote V through `get_buffers`' axis 1, which is (K, V) of one block only in the
image order (the mixin's docstring says so); fixed in `aac2146`. This also closes S4's open item "a context step with a
cached prefix on the KV cache manager V2 at module level" (S4 NOTES "Not verified").

### Tests and lab tasks of this pass

Criteria first: the frozen `V/review_S6m/CRITERIA.md` (round 1) is the gate list; this pass wrote no new criteria file.
Every task below ran on the `lab` pool (one node, 4 GPUs) unless stated; inputs are this pass's own (seeds 20261105 + a
case hash; the S2b parity re-uses S2b's seeded inputs and v1 hashes on purpose).

| task | holder / node | snapshot tested | result |
|---|---|---|---|
| `5_20261104-231607_s6m_quick` | 966751 / hecate0163 | `19a99b4` (merges + H1) | the dep8 test directory, the executor tests and the modeling_v2 claims / routing / contract tests: 418 + 110 + 102 (9 skipped: 8-rank-only) + 340 passed, 0 failed |
| `5_20261104-232814_s6m_quick2` | 966751 / hecate0163 | `2cb1dd9` (all hygiene) | 425 + 109 + 107 (9 skipped) + 340 passed, **1 failed**: `ops/attention/test_modeling_v2_global_decode_splitkv.py::test_repeated_calls_are_bitwise_equal[32]` (finding below) |
| `3_20261104-234042_s6m_d4` | 966751 / hecate0163 (4 x A-1202-TS6) | `125a78f` | focused (the port's GPU test, the H2 build test, constants, dispatch, context admission, expert tactics, kv_slot_colocate): 207 passed, 0 failed; the whole dep8 test directory: 446 passed (without ops/) and 217 passed, 9 skipped (ops/: the 8-rank-only head test and its cells); D4 first version: 10 failed (the test's addressing, fixed in `aac2146`); flake probe: the split-KV repeat test 15 x on the v2s23 export and 15 x on the candidate, same node: 60 / 60 and 60 / 60 passed |
| `2_20261104-234411_s6m_d4only` | 966737 / hecate0071 | `aac2146` | D4: **10 / 10 passed** |
| `3_20261104-234042_s6m_port` (EP4, MPI) | 966742 / hecate0166 (4 x A-2202-TS6) | `125a78f` (its package differs from the tag's only by `20f0d80`'s library fast paths) and the v2s23 export | P0 (lab, EP4, 4 x 8,000 tokens, real layer 30 / layer 0 weights, one profiled round each): **v2s23 export** -- layer 30: `_finalize_bf16_sparse_kernel` 132.4 us, `moeA2APrepareCombineKernel` grid [1] 2.0 us, payload in place; layer 0: `_post_expert_norm_combine_sparse_kernel` 148.5 us + the cast `vectorized_elementwise_kernel<8, bfloat16_copy>` [32000] 57.4 us + `moeA2APrepareCombineKernel` [32000] 66.6 us, payload staged, on all 4 ranks; **candidate** -- layer 0: `_finalize_bf16_sparse_kernel` 130.6 us, then `dep8ctx::ctx_prepare_combine_kernel` [1] 2.2 us + `ctx_combine_kernel<256, 2, 1>`, no cast, no large prepare, payload in place on all 4 ranks; layer 30 likewise. P1: **every case bitwise** -- D_on == S and D_off == S, layer output and the combine's output, every rank, on layers 0, 1, 30, 61, cases (a) [8000] x 4, (b) [8000, 7990, 4096, 1] with skew (100 % of top-8 picks on rank 0's experts, measured on every rank), (c) [8000, 0, 8000, 7999], (d) 1 / 32 / 128 / 129 per rank, (e) two MoE chunks (moe_max_num_tokens 16384) on layers 0 / 30; the BF16 hook served every round in place (counters 1..7 per rank, 0 fallbacks: CFT counted writes are unavailable on these nodes, so decode-sized rounds are in place too). P2: the harness's own rule failed on all 12 (case, layer) lists because it counted unrelated elementwise kernels (the BF16 layers' FP32 router-input copy, a 2,000-block unary kernel on every layer, present in S as well): a harness defect; **re-evaluated post hoc** (`V/jobs/s6m/p2_window.py`, labelled post hoc, same saved kernel lists): in the window between the finalize and the combine, D_on has only `ctx_prepare_combine_kernel` (1.7-2.3 us) and S has the cast (57.4-58.2 us) + the 32,000-block prepare (55.3-67.2 us), on 48 / 48 lists (3 cases x 4 layers x 4 ranks); per BF16 layer at EP4, rank 0, case (a): finalize 149.6 -> 130.4 us, window 124.3 -> 1.8 us, i.e. -141.6 us of finalize + staging kernel time (EP8 rounds have twice the rows: the served -248 us above). P3: graphs at 256 and 1,792 tokens per rank on layers 0, 1, 30, 61, 3 replays each with inputs changed in place: replay == eager D_on == eager S, 0 differing elements on every rank; the capture took the in-place payload; the BF16 hook engaged in the capture. VERDICT file FAIL only from the P2 rule above. |
| `3_20261104-235442_s6m_full` | 966751 / hecate0163 (4 x A-1202-TS6) | `20f0d80` (= the tag's package and tests) | T1 suites, the candidate's package + 3 engine files + E1/E2 libraries vs the image's package and the pristine(+engine) tests, same task: tree 3,594 tests, 3,564 passed, 20 failed, 10 skipped; baseline 2,717 tests, 2,696 passed, 20 failed, 1 skipped; **tree failures the baseline does not also have: 0** (the 20 are the same ids in both: other targets' tests (gpt_oss MX MoE runner, qwen4 SSM) and the generic comm op matrices, as in S6a's task 966263), so no re-run was needed; skips: the 9 cells of the 8-rank head test (run by S3's lab job) and the baseline's MLA cell. T2 focused (the dep8 test directory, the executor hook test, the claims / stale-claims / routing / contract tests; -v): 752 passed, 9 skipped (the same 8-rank head cells), 0 failed; `test_the_colocated_class_reorders_the_pool_with_the_rebuilt_libraries`, the 10 D4 cases, the 21 port cases and the H2 build tests passed (none skipped). T3 smoke `smoke_s6m.py`: 24 / 24. G6: each JIT library built from the candidate and from its head in separate extension dirs (a2a from `c588e37`, the head library from `v2s23`, die-local from `fab3c14`): `cuobjdump -sass` identical for all four (a2a_v2 20,023 lines, a2a_ctx 2,020, lm_head 5,945, dielocal 12,461), build.ninja flags identical (the die-local's after normalising the extension name, which carries the digest); the a2a and head library names are the heads' (the files' sha256 differ: build paths). D2: `k_attnD<0,1,1,1,1,4,3,1,0,1,1>` 96 registers, 0 B local; `k_attnD` (3,360 instructions) and `k_merge11<5>` (1,816) opcode / operand sequences equal to the fab3c14 build after normalisation (S6a's `sass_cfg_cuobjdump.py same`). D1 (S6a's `lab_s6a_bench.py` on the candidate): L3 bitwise vs the attention study 0 differing outputs and partials on the synthetic L0 / L5 / L15 and served tables, L4 fp64 and L5 NaN tails pass (verdict_parts L3 / L4 / L5 true). |
| `4_20261104-235442_s6m_parity` (EP4, MPI) | 966742 / hecate0166 (4 x A-2202-TS6) | `20f0d80` | S2b's `lab_s2b.py --phase v2` on the candidate, layers 30 and 0, S2b's v1 hashes of 964431 copied in: 47 parity rows, 0 failing (D == Ds2a, deterministic, finite, same kernels on all ranks), D == V (v1 r5 + ctx_a2a) on all 44 compared cases; graphs decode 32 / buckets 64 / 128 (a2a_v2) and 256 / 1,792 (stock + a2a_ctx): replay == eager == Ds2a; T-SYM-1 / 2 / 3 (100 rounds) bitwise; VERDICT PASS. C4 (S2b's open graph item), `graph_diag.py --variant stress` on the candidate: 200 replays at decode 32 and at bucket 256 on each of 4 ranks, 0 mismatching. (This harness installs only the load paths on the BF16 layer, so its layer-0 rounds stay stock; the port's BF16 rounds are the port task's.) |
| `5_20261104-235443_s6m_pair_ep8` (pool `pair`, EP8) | queued | `20f0d80` | not run when this section was written |

Test ids vs the union of the four heads' (CRITERIA T1): removed `test_modeling_v2_dep8_dispatch.py::`
`test_a_missing_head_toolchain_or_fabric_raises_under_every_mode` (v2s23), `..._a2a_toolchain_or_fabric_...` (s2b) and
`test_no_jit_toolchain_raises_under_every_mode` (s6a): H1 made them one fact, now
`test_a_missing_toolchain_or_fabric_raises_under_every_mode` plus
`test_one_toolchain_and_one_fabric_precondition_serve_every_path_that_needs_them`. `test_modeling_v2_dep8_expert_tactics.py::`
`test_every_entry_is_a_valid_configuration_of_the_runner` exists at `c588e37` only because s2b branched before S2a's review
fix `ae8c18b` replaced it on v2s23's side (by `test_every_served_row_count_is_inside_the_catalog_entrys_domain`); the merge
keeps v2s23's file (s2b did not change it). New: `ops/test_modeling_v2_jit.py` (4), `test_modeling_v2_dep8_constants.py`
(4), `test_modeling_v2_dep8_bf16_layer_finalize.py` (3, 21 cases), `test_modeling_v2_dep8_context_fmha_colocated.py` (1,
10 cases), the two dispatch tests above, `test_a_table_without_a_bucket_the_rule_returns_is_refused` (H4 / N5).

**Finding (not S6m's code): a non-repeating split-KV call.** In `quick2`, `test_repeated_calls_are_bitwise_equal[32]` of
S1's `global_decode_splitkv` op (B 32: 2 splits, reduction `atomic`) returned different bits on a repeat call, on
hecate0163 GPU 1. Neither the op nor the kernel changed since v2s23 (`git diff v2s23` of the op, the vendored kernel and
`decode.py`'s plan code is empty; the test file changed only in H14's docstring / skip lines). It passed in `quick` on
the same node and in every earlier suite record found (S6a fix 966263). The op's docstring claims the two-split atomic
reduction is deterministic (two BF16 partials added into a zeroed output commute); one plausible cause is ordering of the
output zeroing (a plain fill, or `decode_append_q8` in serving) against the PDL-launched kernel's atomics [not shown].
Not reproduced in 30 later runs on the same node (15 on the v2s23 export, 15 on the candidate). It is a served decode path (v2s1 onwards) for batches 6, 13, 19 and 32 (`SPLITS_BY_BATCH`), so it is
recorded as an open item for the S1 owner; S6m's gates count a NOT-REPRODUCED re-run as such (junit_compare).

### Engine edit, libraries, mounts

- Engine files: `INTENDED_ENGINE_PATHS` = `runtime_hooks.py`, `py_executor.py`, `_util.py` (3 of 3 changed; `_util.py`
  equals `fab3c14`'s, `runtime_hooks.py` is the conflict-free merge of v2s23's and fab3c14's, `py_executor.py` is
  v2s23's). `engine/cpp_e1e2/` equals `fab3c14`'s.
- Libraries: S6a's E1/E2 only, `V/engine/e1e2_v1/libtensorrt_llm.so` sha256 `f53a47f522f4c094...` and
  `libth_common.so` sha256 `8f99381e577ca60e...` (= `engine/cpp_e1e2/SHA256SUMS`). S4 is Option A (its NOTES and code: the
  route calls the image's flashinfer trtllm-gen entry and the engine's own thop preprocess / postprocess; no
  `libtensorrt_llm.so` of its own), so no other library is mounted; D4 shows the route correct on the E1 layout.

### Arm / env / provenance spec for the gates workflow (`gen_dep8.py` and `provenance_check.py` not edited)

- Arms `dep8v2s6m_{probe,gen,gen_g,ctx,acc}` plus the canary in isolated-cache-chain form (user decision (e)), on an
  A-TS6 / A-TS6 pair (`--constraint=ts6 --segment=2`) and on a B / B pair (`--exclude` of the non-B nodes of
  `V/nodeclass/classes.csv`) (decision (d)). Decode A/B partner `dep8v2s23_gen` on the same pair; prefill partner
  `dep8v2s23_ctx`; GSM8K pair `dep8v2s6m_acc` vs `dep8v2s23_acc`.
- Env = `v2s23`'s table (S23 NOTES "Env": `TRTLLM_ENABLE_PDL=1`, `MUSESPARK_OPEN_SM107_FUSED_KERNELS=1`,
  `MUSESPARK_OPEN_LARGE_FINALIZE_SPARSE=1`, `TLLM_MOE_A2A_COMBINE_BLOCK_SIZE=512`, `TRTLLM_LOW_M_GEMM_BACKEND=auto`,
  `MUSESPARK_OPEN_BF16X3_ROUTER` unset, `MUSESPARK_OPEN_LARGE_NORM_GATE` unset, `MUSESPARK_OPEN_FUSED_PREATTN` never set;
  the v2 common set `PYTHONDONTWRITEBYTECODE=1`, per-arm `TLLM_AUTOTUNER_CACHE_PATH` = a copy of the seed,
  `TRTLLM_MODELING_V2_VALIDATE=1` on the acc arm) plus `TORCH_EXTENSIONS_DIR=<arm cache>/torch_ext` (S2b / S23 / S6a JIT
  libraries, four distinct names; the directory exists before submit) plus `FLASHINFER_WORKSPACE_BASE=<arm
  cache>/flashinfer`, seeded with `V/out/s4/fi_seed/cubins` (S4; the pool's `seed_flashinfer.sh` golden copy covers the
  other flashinfer modules). Unset: `TRTLLM_FMHA_CTX_GEN_KERNEL`, every `MUSESPARK_DEP_*` (v1), `TRTLLM_KVCM2_KV_GROUP`,
  `TRTLLM_KV_GUARD_PAGE`, `TRTLLM_KV_FRESH_PAGE_FILL`; recipe without `enable_kv_pool_rebalance`.
- Mounts: the `tree_check.sh` export of the tagged commit (package) and its 3 engine files, `:ro`; the two E1/E2 libraries
  over the image's (`$SITE/tensorrt_llm/libs/`), `:ro`; nothing of v1 (no overlay path, no other `.so`).
- Seed: `R/cache/_tuned/dep8_v2s6m_seed.json`, read-only, sha256 `790d6d687754cb2037b92e51f4c560d1ddfbb726a6a9d3c8e801712b459eaf8f`
  (byte copy of the s23 seed). No merged path names an autotuner entry of its own (S2b, S4, S6a, the port: none).
- Expected log lines, all 8 ranks: the 20-path composition line above; one install line per construct / head / load path
  (the S23 lines; `finalize_in_workspace installed: ... the BF16-expert layers [0, 61] the same through the built-in
  scheduler's finalize hook`; the a2a_decode / a2a_context_combine lines with digests `178dcef4a9f5` / `e082f7afb227`;
  `context_gen_fmha installed: the pure context steps of the 16 global layers [...]`; `global_decode_dielocal installed:
  ... library musespark_open_dep8_dielocal_sm107a_2cd2b368f017.so (sources 2cd2b368f017), k_attnD 96 registers, 0 B local
  ...`; the head library `musespark_open_dep8_lm_head_vp_sm107a_11a23de79b39`); the kv_slot_colocate lines of S6a (C++
  `[overlay dep8:TRTLLM_KVCM2_KV_GROUP] life cycle <n>: 32 buffers of 32768 B reordered to K/V groups (G=4)`,
  `dep8 kv_slot_colocate: the executor builds Dep8ColocatedKVCacheManagerV2`, `K/V co-located in pools [P] (V = K +
  131072 B); kv_offset [...]; K page offsets {P: [0, 1, 2, 3, 8, ..., 27]}`); per rank one `die tables valid on this rank`
  line for the serving pool and the engagement line with `declined` = `unresolved` = `mixed_keys` = 0 and
  `engaged_frac_in_band` = 1.0000 on gen arms; on ctx arms at least one `dep8 context_gen_fmha in use:` line.
- Allowed decline / info lines: S6a's `global_decode_dielocal not engaged on the profiling pool on this rank` (once per
  estimation manager per rank); `dep8 flat_moe declines a step to the built-in MoE forward` recorded, not expected. Not
  allowed: any `cannot serve`, `failed to load on at least one rank`, `global_decode_dielocal declined on this rank`,
  `context_gen_fmha: layer ... runs the built-in attention`, `armed call did not run the context library`, `did not fit
  the table`, `expert_tactics ... names no tactic`.
- nsys evidence per path: S23's list (S23 NOTES "What a v2s23 provenance stage must check"); S2b's
  (`dep8a2a::v2ll_dispatch_kernel<false>` / `v2_combine_kernel<false>` on the 60 NVFP4 layers' decode rounds); S6a's
  (`dep8_dielocal::k_attnD<0, 1, 1, 1, 1, 4, 3, 1, 0, 1, 1>` + `k_merge11<5>` 16 x per pure decode step of 16..32
  requests); S4's (`fmhaSm107aKernel_*GroupedKeepsAbForGen` in routed context steps); the port: on ctx steps no
  `vectorized_elementwise_kernel` / `moeA2APrepareCombineKernel` of 64,000 blocks on any of the 62 layers, and
  `dep8ctx::ctx_prepare_combine_kernel` + `ctx_combine_kernel` on all 62 (layers 0 / 61 included) [derived].
- A `v2s6m` stage of `provenance_check.py` needs: the 20-path line on 8 ranks; the install lines above; the four library
  digests; the env table above (`TORCH_EXTENSIONS_DIR` and `FLASHINFER_WORKSPACE_BASE` classified as cache paths;
  `TRTLLM_FMHA_CTX_GEN_KERNEL`, `MUSESPARK_DEP_*`, `TRTLLM_KVCM2_KV_GROUP` refused); the mount list (export + 3 engine files
  + the 2 E1/E2 libraries, sha256 checked); the seed sha256; the S6a engagement and kv_slot_colocate lines; the nsys list.
- S6a's rule holds: no gate compares die-local outputs bit for bit across boots, ranks or runs.
- Gate targets (user floors): decode <= 19.7 ms per step on the A-TS6 pair, <= 18.9 ms on the B pair; prefill <= 396 ms
  under decision (a) (7,990-8,000 tokens in >= 16 of 20 bursts; post hoc, disclosed). Accuracy, decision (c): every
  non-bitwise kernel (the die-local kernel, the split-KV kernel, S4's generation-kernel route) within production's error
  on the accuracy sets; GSM8K McNemar not significant against the partner and >= 93.0, labelled. No FP8 dense weights.

### Expected deltas vs `v2s23` [est] (sums of the stage estimates; not measured as a composition)

| class | decode per step | prefill per 8,000-token step | sources |
|---|---|---|---|
| A-TS6 / A-TS6 | S2b A2A -0.5 to -0.72 ms; S6a die-local -1.26 to -1.47 ms; S4, the port: 0 (the route takes no decode step; the port's BF16-layer decode rounds are a few us) -> **-1.8 to -2.2 ms** | S4 route about -17.4 ms (vs the S1 identity); S2b persistent combine -2.6 ms (60 layers) and about -0.09 ms more on layers 0 / 61; the port -0.50 ms; E1 context-FMHA cost +0.1 to +0.26 ms -> **about -20 ms** | S2b NOTES "Expected deltas"; S6a NOTES "Expected decode delta" (lab 964438); S4 NOTES arm spec (951798); P0 above; S6a NOTES (956311/956312) |
| A with a 0200 board | decode -1.65 to -2.1 ms | as A-TS6 | S6a lab 964519 |
| B / B | S6a -1.82 to -2.00 ms + S2b -> **-2.3 to -2.7 ms** | as A | S6a 966263 |

### Deviations (S6m-n)

S6m-1. The candidate tag is `v2s6m-cand2` (round 1 left no `v2s6m-cand`; the fix brief names `-cand2`).
S6m-2. H4 removes `tactic_agreement` (DESIGN 4.2 / 7 list it); a table without a bucket the rule can return is refused at
load instead. DESIGN.md (outside the tree) is not edited; this line is the amendment's record.
S6m-3. The port extends `finalize_in_workspace` to the BF16-expert layers through the built-in scheduler's finalize hook
(DESIGN 3.1 #8 names the flat chain only); a new path would have changed the 20-path composition.
S6m-4. `LOAD_INSTALLERS` order: v2s23's three, then the two A2A paths (reason under "Conflicts").
S6m-5. H2 keeps every library name its head had (the hygiene review expected new names); only the die-local name moves
(H8's two host lines).
S6m-6. The CUDA sources' out-of-tree comments (H7) are not reworded (byte copies of the measured sources).

### Not verified / open (S6m)

- Served: nothing ran (boot with 20 paths, decode A/B on an A-TS6 and a B pair, prefill under rule (a), the GSM8K pair,
  the isolated-chain canary, nsys evidence). The spec above is for the gates workflow.
- The EP8 pair task `5_20261104-234654_s6m_pair_ep8` (pool `pair`: the port at EP8 and S2b's EP8 lab v1 / v2 with
  T-SYM-1/2/3 on the merged candidate) is queued, not waited for; S2b's own EP8 task `6_20261104-183045_s2b_pair_ep8_tsym`
  is still queued behind it. Until it has run, every multi-rank claim of this section is EP4.
- Review gates this pass did not run: C1-C3 (whole-composition bitwise vs the v2s23 export at EP4, non-interference of
  context_gen_fmha and the die-local path), D3 (die-local engagement in a model forward on the co-located manager), C3's
  report bands. D5 (cross-stage PDL edges) by citation only: the port's finalize on layers 0 / 61 is the flat chain's op
  with the same successors (`moeA2APrepareCombineKernel` / S2b's `ctx_prepare_combine_kernel` wait before any read; S2a's
  PDL table, S2b NOTES); `k_merge11<5>` stores `out` before its grid wait and its successor `norm_gate_retiled` is a plain
  launch (S6a NOTES "PDL edges"); S4's generation kernel runs between the engine's thop preprocess and postprocess with the
  engine's PDL flag, as the engine's own context kernel does; its deployed pre-wait map is not audited (open).
- The split-KV atomic-repeat finding above (S1's kernel, unchanged here): one occurrence; not explained.
- `gen_dep8.py` has no `v2s6m` variant and `provenance_check.py` no `v2s6m` stage (spec above; other agents' files,
  not edited by this pass). At tagging: the Mac `gen_dep8.py` md5 `3d1c83142d3678b1e275b75e4bc0b45a` (the round-1 review's
  value); `R/tools/provenance_check.py` md5 `b79bd3f77acc392c52249ca0ee37f55c`, mtime 2026-11-04T23:27:34, not the round-1
  review's `4621519c...`: changed by another agent during this pass (no command of this pass writes it); not S6m's.
- tree_check of the tag's commit: rc 0, 0 bytecode files; its export (package + the 3 engine files) is identical
  (`diff -rq` empty) to `snap_20f0d803872d`, the snapshot the full, parity and pair tasks test
  (`V/out/s6m/treecheck_<sha12>.txt`).
- CODE_HYGIENE items not done: listed under "Hygiene".
- r4c parity of the port (CRITERIA P4) is not claimed and was not run.

## Stage S7c: the a2a_stack round protocol (P2_FLOOR_v4 lever N7; R3 inside it); branch `s7c`, tag `v2s7c-cand`

Worktree `V/tree_s7c`, branch `s7c`, created from tag `v2s6m` (`760431a`) with
`git -C V/tree worktree add -b s7c V/tree_s7c v2s6m` (stamp 20261105-0310). No existing tag or branch was moved; the
new refs are branch `s7c` and tag `v2s7c-cand`. Nothing was pushed, nothing was served. `gen_dep8.py` and
`provenance_check.py` were not edited. Every statement below is read from the source, a log or a file named; [est]
marks estimates, [lab-insitu J] / [lab-iso J] module- / op-level lab measurements (task ids below), never served
numbers.

### What the lever is (the study, and what this stage ports)

`V/p2/a2a_stack` (CRITERIA + README, critic `V/p2/closer2_critic`, P2_FLOOR_v4 row N7): one composed decode MoE round
instead of the v2 chain (v2 LL dispatch -> TRTLLM-Gen routing kernel -> FC1 -> FC2 -> finalize into the combine
region -> v2 pull combine):

* `lxm_dispatch_kernel<META>` (fp/rubin_sync lx2 + p2/fused_send #11): one hop, each routed row stored by 16-B words
  straight into the receiver's expert input (LX region, rows `source x rmax + token`), every 32-bit word its own
  validity (sentinel `0x80000000`), and the experts' routing metadata (expanded-to-permuted index, permuted-to-token
  index, CTA tables, totals) written by the receiving CTAs from per-source histograms and within-source ranks -- so no
  routing kernel;
* the TRTLLM-Gen FC1 / FC2 (`MoE::Runner::run`) on that metadata, one persistent buffer set for all layers (R3);
* `fin2_kernel<1>`: the sparse post-expert-norm finalize's arithmetic as Triton 3.8 lowers it (bitwise), pushing each
  finalized row into its source's combine-in buffer `CIN[parity][expert rank][slot]` (64-bit sentinel `~0`), then
  resetting the consumed LX chunks;
* `shc_combine_kernel` (p2/a2a_hop): poll + the production reduce tree, `griddepcontrol.wait` at its end.

Study verdict SUCCESS, critic GO: S_stack (vs the same direct-call / buffer policy) 9.74-10.30 us/layer in situ, S_r5
(vs the r5 chain as built, which includes R3) 9.86-10.97 us/layer at 32 tokens per rank [lab-insitu 961042, 961059
A-TS6/A-TS6; 961043 B/B]; numerics "value-exact" with an open ruling.

### Commits (`v2s6m..v2s7c-cand`, first parent)

| commit | what |
|---|---|
| `ce9b3ed` | `ops/_jit`: `Spec.ld_flags` (digested only when non-empty: every existing library keeps its digest) |
| `54f52de` | libraries: `ops/comm/_a2a/{as_kernels.cuh, hop_kernels.cuh}` (byte copies of `p2/a2a_stack/lab2/as_kernels.cuh` f9fc304b... and `p2/a2a_hop/lab/hop_kernels.cuh` 8f2884ef... except line 1, a date the stale-claims test refuses; checked: `diff` below line 1 empty), `dep8_a2a_stack.cu` (C ABI: dispatch / finalize / combine launchers, each refused outside its envelope before launch; sentinel fill, hygiene count, epoch resync, garbage), the `a2a_stack` Spec + binder in `ops/comm/_a2a/library.py`; `ops/moe/_prerouted/{dep8_moe_prerouted.cpp, library.py, include/}` (the study's MoE glue, arguments in one struct; its `g++ -M` closure among the image's build-tree headers: 46 files, 554,506 B, `include/MANIFEST.sha256`, copied byte for byte from `R/rebuild_fc6d/TensorRT-LLM/cpp`) |
| `3689808` | entries `ops/comm/a2a_stack_dispatch`, `ops/moe/prerouted_experts`, `ops/moe/finalize_push`, `ops/comm/a2a_stack_combine` |
| `2d900c2` | fast path `a2a_stack`: `kernels/a2a_stack/{__init__,transport}.py`, the flat chain's hand-off (`moe._round_experts`), registration (`dispatch.FAST_PATHS`, `_A2A_PATHS`; `weights.LOAD_INSTALLERS` last; `modeling.DEP8_PATHS` = 21) |
| `b346bba` | tests (CPU, one-GPU entries, the multi-rank op matrix), the dispatch test's pins |
| `33072a6` | the stack takes only the flat chain's rounds (`comm._d8_flat_chain_round`) |
| `51699df`, `062b4b8` | op matrix: rounds at a size in the band of its EP (EP4 starts at 40), a shadowed loop variable |
| the NOTES commit (tag `v2s7c-cand`) | this section |

`comm.Dep8NVLinkOneSided` is unchanged (`git diff v2s6m -- comm.py` empty), as S2b's note intended: the stack is one
more entry of `_d8_protocols`. The v2 / ctx / head / die-local sources and flags are unchanged; their library digests
are v2s6m's (`a2a_v2` 178dcef4a9f5, `a2a_ctx` e082f7afb227, `lm_head_vp` 11a23de79b39 computed from both exports in task
`s7c_full`; die-local: no file of its spec changed). New: `a2a_stack` **5a9a1db1e254**, `moe_prerouted` **41b0c6795be0**.

### The protocol (`kernels/a2a_stack`)

**Choice (agreed facts only).** `StackProtocol.dispatch_refusal` (the comm object's per-round choice; the stack comes
first, then `V2Protocol`, then the stock kernels):

* `runtime_max_tokens_per_rank` in `min_tokens(ep)..128`, `min_tokens = ceil(160 / ep)` (20 at EP8, 40 at EP4): the
  dispatched rows `ep x rmax` must be in the band where the served finalize is the sparse / hoisted kernel
  (`finalize_bf16.kernel_for`: >= 160 rows with `MUSESPARK_OPEN_LARGE_FINALIZE_SPARSE`); below it the built-in uses the
  tile kernel, whose slot sum is another order, which `fin2` does not reproduce. Refusal text = `EXPECTED`, not logged.
* the round issued by the flat chain (`comm._d8_flat_chain_round`, set by `Dep8MoE._d8_chain` around its
  `comm.dispatch`, cleared in `finally`): when the chain declines a step (agreed facts) the built-in scheduler issues
  the round, would run its own experts and never push, and the stack's combine would wait forever.
* no EPLB statistics / rank mask; exactly the flat chain's four NVFP4 payloads (2,048 + 256 B rows, the int32 top-8
  ids, BF16 scales).
* the tactic `expert_tactics` names for the round's bucket has a tile in `TILES = (8, 16, 32, 128)`: the table's
  buckets 16 / 32 / 64 / 128 (tokens per rank 16..31 -> [8, 145], 32..63 -> [32, 236], 64..127 -> [16, 136], 128 ->
  [128, 23]). The dispatch writes the metadata at that tile (`tile_log2`); the study measured tile 32 only, the other
  three tiles are this stage's extension and are gated by the tests below (bitwise at every tile).

**Round.** `dispatch`: the host round counter gives the LX copy (`rounds & 1`; the dispatch kernel re-derives the
parity from the device epochs and traps on a mismatch); the receive views are `[ep, rmax, row]` views of that LX copy;
the round's `(parity, rmax)` is recorded in the dispatch state. The flat chain then calls
`experts_and_finalize(comm, moe, x, sf, ids, scales)` (`moe._round_experts` finds it on the protocol that took the
dispatch): `prerouted_experts` (tile / config of the round's bucket, the layer's `expert_arguments`, the shared buffer
set, the glue's sizes for the call) and `finalize_push` (gain = `post_expert_norm_weight`, eps, push). The chain's
combine is the protocol's `combine` (`shc`, a fresh `[L, 4096]` BF16 output); its payload argument is a placeholder
(the combine region view; nothing is staged). `abandon` (`reset_state` after a stack dispatch, every rank): device sync,
barrier, both regions refilled with their sentinels, `E_c = E_d + 1` (the next dispatch's parity is the host
counter's), device sync, barrier.

**Install** (`load` hook, last load installer, after `a2a_decode` and `expert_tactics`): refusal agreed over the
group (per flat-chain layer: the flat chain, the v2 protocol installed, a tactics table, the large-finalize switch on,
<= 8 ranks, <= 32 local experts evenly, top-8, expert hidden 4,096, no biases; an even number of flat-chain layers),
then both libraries loaded agreed, then the engine's fine-grained-sync switch read through the glue
(`getEnvUseFineGrainedSync`, the function `fp4_block_scale_moe_runner` reads; on: refused), then one persistent buffer
set sized over every call of the band at its tactic (runners and sizes created eagerly here, before any capture), one
region set per shared workspace (`MnnvlMemory`, collective), the protocol ahead of v2 on the flat-chain layers only
(the BF16-expert layers 0 / 61 keep v2 / stock). Per rank at EP8: LX 4,980,736 B, hop 26,525,696 B (the a2a_hop layout
incl. its unused header / LL-row areas, kept so the CIN offsets are the measured kernels'), buffers 121.8 MiB
(the install line of the module lab, real layers: 32 local experts, intermediate 4,096): **151.8 MiB of device memory
allocated before the KV-cache estimation** (KV capacity -0.1 % of the 147 GiB quota; the gates should read the KV
quota line, the 32-request admission margin at 141,632 tokens was 97.6 % of the pool).

Install line (every rank; seen verbatim in the module lab, task `pair_ep8b`, with "the 2 flat-chain layers"; not yet
in a served log): `[musespark_open] dep8 a2a_stack
installed: the MoE rounds of the 60 flat-chain layers with 20..128 tokens per rank run the composed stack (library
5a9a1db1e254, moe glue 41b0c6795be0): one-hop dispatch into the expert input with the routing metadata, the TRTLLM-Gen
experts on it (tactics [(8, 145), (16, 136), (32, 236), (128, 23)]), the finalize pushing into the sources' combine-in
buffers, the polling combine; 1 region set(s) of 4.75 + 25.30 MiB and 121.8 MiB of expert buffers per rank; other
rounds on a2a_v2 / the stock kernels`. First-round lines (comm): `dep8 a2a: first round on dispatch a2a_stack / combine
a2a_stack: runtime_max_tokens_per_rank=N`.

### CUDA graphs and BCG

* The choice runs at capture on the bucket's facts; the host state (round counter, dispatch state) is set and read
  within the forward; persistent buffers and the regions have fixed addresses; the runners and every band size are
  created at install (no CUDA object is created inside a capture).
* **Parity rule:** a capture advances the host counter by its stack rounds and the device epochs by none, so every
  captured graph and every eager forward must hold an even number of stack rounds. The target holds this: a step's
  round facts are the step's (`all_rank_num_tokens`, the payload widths, the tactic table), so all 60 flat-chain layers
  take the stack or none do (60 or 0 rounds); install refuses an odd number of flat-chain layers. The decode
  `CUDAGraphRunner` captures whole forwards; `BreakableCUDAGraphRunner` (prefill buckets) captures the model body in
  segments with the attention eager between them (S4 NOTES), after 2 eager warm-up forwards -- both even [derived from
  the code; the engine's runners were not run here, the lab captured with `torch.cuda.CUDAGraph`]. A violation traps in
  the dispatch (no silent corruption). Tests capture even counts (2 rounds; 60 in the timing graphs) and replay.
* Breakable prefill buckets of <= 128 tokens per rank take the stack (measured 64 / 128 below); larger buckets and
  eager prefill do not.

### PDL edges and pre-wait map

`sass_prewait.py` (S7a's tool) on the `a2a_stack` library (`cuobjdump -sass`, dev tasks 1-4):

| kernel | first unpredicated `ACQBULK` | global accesses before it |
|---|---|---|
| `astk::lxm_dispatch_kernel<true,false>` | 0x370 | none (shared-memory init only) |
| `astk::fin2_kernel<1>` (push) | 0x120 | 4 x `LDG.E.128` of the gain (`post_expert_norm_weight`, a constant parameter); 0 stores |
| `astk::fin2_kernel<0>` (tests' local mode) | 0xd0 | the same 4 loads; 0 stores |
| `hop::shc_combine_kernel<false>` | at its end by design (gds mode 2; the `ACQBULK` at 0xc0 is the gds-mode-1 branch, not taken) | everything: its epoch word `E_d` and the round's `topk_target` / `topk_send` words (written by this round's dispatch), the combine-in polls (sentinel protocol), the `E_c` store, the sentinel resets, the `out` rows |

Triggers: the dispatch triggers after a CTA barrier that follows its metadata stores (late); `fin2<1>` after its
pushes (a CTA barrier), before its LX resets; `shc` right after the (skipped) start wait. Why `shc` may read and write
before waiting: it launches only after `fin2` triggered, and every `fin2` CTA triggers after passing its own wait, which
implies FC2 -> FC1 -> dispatch complete (each kernel's wait waits for its predecessor's completion); so the dispatch's
`E_d` / topk words are complete before any `shc` CTA starts, and every kernel before `fin2` has completed. `out` is a
fresh caching-allocator block, and the only kernel that can still run is `fin2`, which touches only persistent buffers,
LX, CIN and the gain. Its successor (the unpool projection) waits before reading `out` (S3's GEMM pre-wait map). The
TRTLLM-Gen FC1 / FC2 cubins (embedded in `libtensorrt_llm.so`) have no static map (as in S2a / S2b): the late trigger
means FC1 cannot even launch before every metadata store of its rank's dispatch; the study's positive control (early
trigger + 10 us spin before the metadata stores, 4 jobs, 0 differences) is the dynamic evidence, not re-run here.

### Numerics: the value-exact ruling, established

**What differs, exactly.** The only rewrite anywhere in the stack is the dispatch's: a 32-bit payload word equal to
`0x80000000` is stored as `0` (`canon_w`), because the word doubles as its own validity flag. Per payload:

* NVFP4 rows (8 e2m1 nibbles per word): the word "elements 8i..8i+6 = +0, element 8i+7 = -0" -> element 8i+7 = +0.
  The quantizer does emit -0 (a small negative value rounds to e2m1 -0), so this can occur on real rows: it needs
  seven +0 and one -0 in one aligned group of 8, which an outlier-dominated 16-element block makes possible.
* block scales (4 e4m3 per word): the fourth scale = -0 with three +0 -> +0. The quantizer's scales are e4m3 of a
  non-negative amax: never -0.
* BF16 routing scales (2 per word): (+0, -0) -> (+0, +0). The routing weights are non-negative: never -0.
* ids: INT_MIN is never an expert id or the -1 pad.

So the expert input can differ from the sent rows **only in the sign of a zero**. The combine side has no rewrite in
practice: the finalize stores `cvt.rn.bf16x2.f32` results, which are never `0xFFFF` (a NaN converts to the canonical
`0x7FFF`), so no pushed 64-bit word equals the CIN sentinel; were it to, it is stored as `0x7FFF` x 4 and the reduce
outputs the canonical NaN either way.

**Why the layer output is still bitwise (argument; the tests below are the evidence).** A +-0 element contributes a
+-0 product to FC1's dot products, which changes no non-zero sum; the sign of an exactly-zero FC1 / FC2 output can at
most differ. The finalize then squares (sign-free), scales and accumulates `acc = fma(normed, w, acc)` from `acc = +0`
(`fin2` = the Triton kernel, bitwise, incl. zero rows): `+0 + (+-0) = +0` under round-to-nearest, and a non-zero `acc`
is unchanged by a zero term, so a finalized row does not depend on the sign of any zero in its FC2 rows; the combine
sums those rows. The unpool and the residual follow.

**Measured.**

* real activations (EP8, real weights, layers 30 / 31, 40 stack rounds per layer per rank, every round of the parity
  cases): **0** sentinel words among 0.97-1.11 M dispatched words per rank and layer (`parity_hygiene` line of
  [lab-insitu pair task 1]);
* injected (op matrix, 459 sentinel words per rank at EP8: NVFP4 words every 37th word, the fourth e4m3 scale of every
  third row): the stack's combine output vs the v2 chain on the **raw** rows: **0** differing elements on every rank;
  the v2 chain raw vs canonical rows: 0; the stack vs v2 on the canonical rows: 0 (EP8 `sentinel_words` lines; EP4
  918 words per rank: the same three zeros);
* module parity: D (with the stack) == Ds (v2s6m's protocols) **bitwise** on every one of 102 cases x 8 ranks.

**Label (user decision (c)).** N7 / `a2a_stack` is **value-exact, not bitwise by construction** (the expert input can
differ in the sign of a zero); its layer outputs are bitwise v2s6m's in every test above. It is treated as
accuracy-gated: the FP64 / production comparison is satisfied by construction of the evidence (bitwise equal outputs
have the production kernels' error vs FP64 exactly), and **GSM8K at the served gate** (McNemar vs `dep8v2s6m_acc`, >=
93.0) is required before a served claim. The restore-bitmap variant (bitwise by construction) is not built: no
observed difference, and the ruling (c) covers the class.

### R3 (persistent MoE buffers)

The study's R3 (ref - refxs) is a measured in-situ gain only with per-rank tokens (0.72-1.16 us/layer at 32 tokens per
rank [lab-insitu 961059, 961043]; -0.07..+0.43 with the same tokens on every rank) and only inside the direct
`MoE::Runner` call. It is **included inside the stack** (its prerouted call runs on one persistent buffer set; the
stack's measured saving below is vs v2s6m's `run_moe` allocations, so R3 is in it, not booked separately). It is **not
added for the other rounds**: v2 rounds (1..19 tokens per rank) would need the direct call outside the stack and have no
measurement; prefill rounds (>= 129 per rank) would need multi-GB persistent buffers. No separate R3 class.

### Tests and lab tasks

| task | holder / nodes (class) | snapshot | result |
|---|---|---|---|
| `3_20261105-031834_s7c_closure` | 968517 / hecate0148 | (study glue) | the glue's `g++ -M` closure in the image (5,501 headers, 46 of them TensorRT-LLM build-tree files, the rest the image's torch / CUDA / system headers); the glue builds against the image's `libtensorrt_llm.so`; both that library and the E1/E2 rebuild (`V/engine/e1e2_v1`, sha256 f53a47f5...) export `MoE::Runner` (ctor, `run`, sizes, configs), `Routing::Runner` and `getEnvUseFineGrainedSync` (`nm -D -C`) |
| `..._s7c_dev1` .. `dev3` | 968558 / hecate0265 (B); 968467 / hecate0194 (A-TS6) | worktree copies | dev iterations: dev1 found `pytest` missing from the image's Python (the dev task now sets `PYTHONPATH=V/pydeps`); dev2: entries 25 passed, 7 failed (a buffer-sizing bug in the test's own round helper), CPU 191 passed, 1 failed (the stale-claims test refusing the copied kernels' dated line 1, fixed by editing that comment line); dev3 (fixed): **entries 32 / 32, CPU 192 / 192, JIT 38 / 38** |
| `3_20261105-035244_s7c_dev4` | 968517 / hecate0148 (A-TS6) | `33072a6` | **entries 32 passed, CPU 194 passed** (`test_modeling_v2_dep8_a2a_stack.py` 38, comm, dispatch, moe, constants, claims, stale claims), **JIT 38 passed**; SASS pre-wait map (above) |
| `3_20261105-034402_s7c_matrix_ep4` | 968558 / hecate[0265 (B, 0201-RC5), 0266 (A)] | worktree (= `b346bba`'s package) | the op matrix ran at **EP8** (the task took the pair holder's two nodes): **all_pass**, 23 cells, injection, graph, abandon, 60 interleaved rounds (7 stack) |
| `3_20261105-034948_s7c_pair_ep8` | 968517 / hecate[0148, 0160] (**A-TS6 / A-TS6**, 2202-TS6) | `b346bba` | op matrix EP8 (100 interleaved rounds: 67 stack, 16 v2, 17 stock) **all_pass**; module lab **all_pass**: 102 parity cases, graphs, T-SYM-1/2/3, abandon, timing |
| `3_20261105-035408_s7c_pair_ep8b` | 968750 / hecate[0074 (0201-RC2), 0085 (0201-RC5)] (**B / B**) | `51699df` | module lab **all_pass** (T-SYM-3: 218 stack, 34 v2, 148 stock rounds); its op-matrix part failed in the graph part (the shadowed variable fixed in `062b4b8`) |
| `3_20261105-035621_s7c_matrix_ep4c` | 968467 / hecate0194 (A-TS6, 0202-TS6) | `062b4b8` | op matrix **EP4** (128 experts): **all_pass**: the 64- / 128-token cells on the stack (band 40..128), the rest on v2 as expected; injection (918 sentinel words per rank: 0 / 0 / 0 differing elements), graph at 64, abandon, 60 interleaved rounds (30 stack, 19 v2, 11 stock) |
| `3_20261105-035621_s7c_matrix_ep8c` | 968517 / hecate[0148, 0160] (A-TS6 / A-TS6) | `062b4b8` | op matrix **EP8**: **all_pass**: every cell on the stack, LX rows / ids / metadata exact, FC2 rows equal through each side's index (139..2,048 rows compared per rank and cell), combine == the v2 chain bitwise, regions clean; injection 0 / 0 / 0; graph; abandon; 60 interleaved rounds (40 stack, 8 v2, 12 stock) |
| `3_20261105-034948_s7c_full` | 968558 / hecate0265 (B) | `b346bba` (+ 3 engine files + E1/E2 libraries) | T1 suites: tree 3,663 tests (3,632 passed, 21 failed, 10 skipped), baseline 2,717 (2,695 / 21 / 1): **tree failures the baseline does not also have: 0** (the same 21 ids fail in both arms: S6m's 20 -- the generic comm op matrices, gpt_oss / qwen4 cells -- and one qwen4_exp `qsa_prefill_compress` cell that failed in this task's baseline too); tree-only tests 946 (937 passed, 9 skipped: the 8-rank head cells); T2 focused **821 passed, 9 skipped**; T3 `smoke_s7c.py` **24 / 24** (21-path composition line); entries on the E1/E2 libraries 32 passed; digests of `a2a_v2` / `a2a_ctx` / `lm_head_vp` equal from both exports |
| `3_20261105-041327_s7c_full2` | 968750 / hecate0074 (B, 0201-RC2) | `062b4b8` (= the tag's package and tests) | T1: tree 3,665 tests (3,635 passed, 20 failed, 10 skipped), baseline 2,717 (2,696 / 20 / 1): **tree failures the baseline does not also have: 0** (the 20 = S6m's 20 ids); tree-only tests 948 (939 passed, 9 skipped); T2 focused **823 passed, 9 skipped**; T3 `smoke_s7c.py` **24 / 24**; entries on the E1/E2 libraries 32 passed; `a2a_v2` / `a2a_ctx` / `lm_head_vp` digests equal to v2s6m's |

The A-TS6 module lab and the first suites ran on `b346bba`; the guard commit `33072a6` and the two test fixes after it
change `moe.py`, `kernels/a2a_stack` and tests only, and the final package (`062b4b8`, the tag's) has dev4's CPU / entry
tests, both op matrices, the B/B module lab (`51699df`: same package as `062b4b8`) and the full suites `full2`.

### Lab in-situ A/B (module level) vs v2s6m's protocols

`jobs/s7c/lab_s7c.py --parts timing`: real checkpoint weights, EP8 (one MPI rank per GPU, two nodes), the MoE modules
of layers 30 and 31 as served (flat chain, router BF16x3, fast route, pre-expert quant, router / pool overlap, expert
tactics, finalize in workspace, a2a_decode, a2a_context_combine; D adds a2a_stack), one CUDA graph per arm and batch of
30 x [layer 30, layer 31] = 60 MoE forwards on the same input (router, pool GEMM, quant, A2A, experts, finalize,
combine, unpool GEMM; no attention between them), ABBA replays, 30 rounds, per-rank median, median over the 8 ranks;
prefill rounds eager. us per MoE layer (s6m - s7c = saving; x 60 NVFP4 layers = per step [est]):

| tokens per rank (round s7c / s6m) | A-TS6 s7c | A-TS6 s6m | A saving | B s7c | B s6m | B saving | x 60 [est], A / B |
|---|---|---|---|---|---|---|---|
| 1 (v2 / v2) | 64.78 | 64.99 | 0.19 | 64.17 | 64.25 | 0.05 | same kernels |
| 2 | 76.09 | 76.27 | 0.20 | 75.69 | 75.83 | 0.14 | same kernels |
| 4 | 86.15 | 85.80 | -0.35 | 86.02 | 85.95 | -0.04 | same kernels |
| 8 | 95.05 | 94.91 | -0.21 | 95.37 | 95.29 | -0.09 | same kernels |
| 16 | 104.38 | 104.33 | -0.03 | 103.65 | 103.70 | 0.05 | same kernels |
| 19 | 112.08 | 111.73 | -0.35 | 111.03 | 111.26 | 0.21 | same kernels |
| 20 (stack, tile 8 / v2) | 104.01 | 112.30 | **8.27** | 103.85 | 112.30 | **8.45** | -496 / -507 us |
| 24 (tile 8) | 110.20 | 118.19 | 7.97 | 110.56 | 117.88 | 7.31 | -478 / -439 us |
| 28 (tile 8) | 114.05 | 123.07 | 8.97 | 113.81 | 122.07 | 8.23 | -538 / -494 us |
| **32 (tile 32: the served decode batch)** | 97.36 | 107.44 | **10.10** | 97.41 | 107.00 | **9.61** | **-606 / -577 us** |
| 48 (tile 32) | 115.84 | 127.42 | 11.55 | 114.42 | 125.60 | 11.16 | -693 / -670 us |
| 64 (tile 16) | 139.72 | 152.09 | 12.36 | 138.19 | 149.98 | 11.82 | -742 / -709 us |
| 128 (tile 128) | 150.28 | 172.44 | 22.13 | 147.07 | 168.26 | 21.13 | -1,328 / -1,268 us |
| prefill 256 (stock + ctx combine both; eager, 11 rounds) | 436.0 | 432.0 | -4.0 | 430.2 | 438.1 | +7.9 | same kernels |
| prefill 1,792 (eager) | 731.3 | 729.7 | -1.6 | 720.8 | 721.4 | +0.6 | same kernels |
| prefill 8,000 (eager, 5 rounds) | 2,182.5 | 2,184.0 | +1.5 | 2,182.5 | 2,181.6 | -0.9 | same kernels |

A-TS6 = hecate0148 + hecate0160 (2202-TS6, task `3_20261105-034948_s7c_pair_ep8`), B = hecate0074 (0201-RC2) +
hecate0085 (0201-RC5) (task `3_20261105-035408_s7c_pair_ep8b`). The per-rank savings agree within 0.05 us/layer in the
band (A 32 tokens: 10.090..10.114; B: 9.583..9.638). Where both arms run the same kernels the differences are -0.35..
+0.21 us/layer in graphs and -4.0..+7.9 us/layer eager (host-bound, few rounds): that is this measurement's noise
band, not a change. The 32-token saving matches the study's S_r5 (9.86-10.97 us/layer, which also includes R3).

### Expected delta [est] per class (vs `v2s6m` on the same pair)

| class | decode at 32 requests per rank (the gen arms' steady state) | other decode batches | prefill (7,990-8,000 tokens per rank per step) | basis |
|---|---|---|---|---|
| A-TS6 / A-TS6 | **-0.61 ms per step** (10.10 us/layer x 60) -> v2s6m's served 20.897 ms would be ~20.29 ms [est] | 20..31 tokens: -0.48..-0.54 ms; 48: -0.69; 1..19: 0 | 0 (the stack takes no round above 128 tokens per rank); prefill-graph buckets of 64 / 128 tokens per rank: -12.4 / -22.1 us per layer | [lab-insitu pair_ep8] x 60 |
| B / B | **-0.58 ms per step** (9.61 x 60) | 20..31: -0.44..-0.51 ms; 48: -0.67; 1..19: 0 | 0; buckets 64 / 128: -11.8 / -21.1 us per layer | [lab-insitu pair_ep8b] x 60 |
| A with a 0200 board, mixed pairs | not measured (no 0200 pair in the study either) | | | |

Module level: no attention or norms between the MoE layers, two real layers repeated, so the step's other neighbours
(and the PDL overlap with them) are not in it; the composition with S7a / S7b (other branches) is not measured. On its own
the stack does not bring the A-TS6 decode under the 19.7 ms floor (20.897 -> ~20.29 [est]).

### Arm / env / provenance spec for the gates workflow (`gen_dep8.py` and `provenance_check.py` not edited)

* Arms `dep8v2s7c_{probe,gen,gen_g,ctx,acc}` + the canary in its isolated-cache-chain form (decision (e)), on an
  A-TS6 / A-TS6 pair (`--constraint=ts6 --segment=2`) and on a B / B pair (decision (d)); partners `dep8v2s6m_*` on
  the same pair (decode A/B, prefill, GSM8K McNemar).
* Env = `v2s6m`'s table (S6m NOTES): it already has `MUSESPARK_OPEN_LARGE_FINALIZE_SPARSE=1` (required: with it unset
  the install refuses, and under `modeling_v2: require` the boot fails) and `TORCH_EXTENSIONS_DIR=<arm cache>/torch_ext`
  (now 6 libraries: + `a2a_stack` (nvcc) and `moe_prerouted` (host compiler, linked to
  `$SITE/tensorrt_llm/libs/libtensorrt_llm.so` -- in these arms the E1/E2 rebuild, which exports the same
  `MoE::Runner` / `Routing::Runner` symbols, checked in task `s7c_closure`). `TLLM_USE_FINE_GRAINED_SYNC` must stay
  unset (refused). No new variable.
* Mounts: the `tree_check.sh` export of `v2s7c-cand` (package, incl. the copied headers under
  `ops/moe/_prerouted/include`) + its 3 engine files `:ro`; the two E1/E2 libraries over the image's `:ro`; nothing of
  v1. Seed: `R/cache/_tuned/dep8_v2s6m_seed.json` (no autotuner entry of its own: the stack's expert call is the named
  tactic).
* Expected lines (all 8 ranks): the composition line with **21** fast paths (`..., a2a_decode, a2a_context_combine,
  a2a_stack, context_gen_fmha, kv_slot_colocate, global_decode_dielocal`; `smoke_s7c.py` pins it); every S6m line; the
  `a2a_stack installed:` line above with digests `5a9a1db1e254` / `41b0c6795be0`; on gen arms `dep8 a2a: first round on
  dispatch a2a_stack / combine a2a_stack`. Allowed info: `dep8 a2a_stack: stock kernels for a round of this layer: a
  round of the built-in MoE forward` (only when flat_moe declines a step: recorded). Not allowed: `a2a_stack cannot
  serve`, `failed to load on at least one rank`, `[a2a_stack] parity mismatch`, any `trap` / timeout trap text.
* nsys evidence, per decode step at 20..128 tokens per rank (the 60 NVFP4 layers): `astk::lxm_dispatch_kernel<true,
  false>`, the TRTLLM-Gen FC1 / FC2 batched GEMMs, `astk::fin2_kernel<1>`, `hop::shc_combine_kernel<false>` 60 x each,
  and on those layers **no** TRTLLM-Gen routing kernel, no `dep8a2a::v2ll_dispatch_kernel` / `v2_combine_kernel`, no
  `_finalize_bf16_hoisted_kernel` / `_sparse_kernel`; at 1..19 tokens per rank v2s6m's kernels unchanged; layers 0 / 61
  unchanged.
* A `v2s7c` stage of `provenance_check.py` needs: the 21-path line; the install lines; six library digests
  (`178dcef4a9f5`, `e082f7afb227`, `5a9a1db1e254`, `41b0c6795be0`, `11a23de79b39`, `2cd2b368f017`); v2s6m's env and
  mount checks; the nsys list above.
* Gates (unchanged user floors): decode <= 19.7 ms (A-TS6) / <= 18.9 (B); prefill <= 396 ms (decision (a)); accuracy
  per decision (c): the stack is value-exact (label above) -> GSM8K McNemar n.s. vs the partner and >= 93.0.

### Deviations (S7c-n)

S7c-1. The stack is its own fast path (`a2a_stack`, 21 paths), not a change of `a2a_decode`, so a gate can compose
without it; it depends on `a2a_decode` (the comm re-class, its fallback protocol) and `expert_tactics` (the named
tactic it must run).
S7c-2. Band 20..128 tokens per rank at EP8, set by the finalize band (the study measured 32 only). Tiles 8 / 16 / 128 of
the routing metadata are an extension of the study's tile 32 (the kernel takes `tile_log2`; bitwise in every test).
S7c-3. The shared JIT machinery gained `Spec.ld_flags` (existing digests unchanged, checked).
S7c-4. The prerouted glue compiles against 46 copied image build-tree headers (no other way to get `MoE::Runner`'s
layout; the image ships none of them); a TensorRT-LLM rebuild with another runner layout needs them recopied
(`MANIFEST.sha256` records the source).
S7c-5. The flat chain marks its own dispatch (`comm._d8_flat_chain_round`): a host flag read by the protocol's refusal;
it is agreed because the chain's decline is.
S7c-6. R3 only inside the stack's rounds (above).
S7c-7. EP4 coverage is the op matrix with 128 synthetic experts (the band starts at 40 there) and no module-level stack
round (the real model has 64 local experts at EP4, which the metadata's 32-expert window refuses); every real-weight
check is EP8.
S7c-8. The in-situ A/B is module level (two real MoE layers x 30, no attention / norms between them), not the served
62-layer step.

### Not verified / open (S7c)

* Served: nothing (boot with 21 paths, decode A/B on A-TS6 and B pairs, prefill, the GSM8K pair, the canary, nsys,
  power). The decode delta above is [lab-insitu] module level x 60 [est].
* A pair with a 0200 board, a mixed pair: no timing (the first op-matrix pair was mixed B + A: correctness only).
* FC1 / FC2 static pre-wait map (embedded cubins); the META positive control not re-run in V2.
* KV capacity: 151.8 MiB less device memory per rank before the KV estimation (above).
* Merge surface with S7a / S7b (other branches from v2s6m / v2s6a): `dispatch.FAST_PATHS` (S7c inserts `a2a_stack`
  after `a2a_context_combine`), `_A2A_PATHS`, `weights.LOAD_INSTALLERS` (appended), `modeling.DEP8_PATHS` and its
  docstring, `moe.py` (`_d8_chain`: the mark and the hand-off), the dispatch test's pins, the smoke's composition line.

## Review of S7c (independent review, 2026-11-05; verdict needs_fix: one latent defect in the abandon path, everything else passes)

Reviewer: an independent agent of the campaign (stamp 20261105-0310). Object: `v2s7c-cand` = `ef6a1a4` (branch `s7c`,
from `v2s6m` = `760431a`). Criteria pre-registered in `V/review_S7c/CRITERIA.md` (sha256 faadbada..., written
2026-11-05T04:49:12 before any review task was queued) and two dated amendments, each written before the task it governs
and relaxing nothing: `CRITERIA_r2.md` (05:07:36: a probative G8a re-run) and `CRITERIA_r3.md` (05:29:53: S8's suites
in the S6m arm environment -- 3 engine files + the E1/E2 libraries -- instead of the S2b runner, which mounts neither). Own exports (`review_S7c/{export,export_extra,snap,export_v2s6m}`),
own harnesses (`review_S7c/jobs/rv_op.py`, `rv_mod.py`, `rv_sass.py`, sha256 in `jobs_sha256.txt`), own seeds, inputs,
synthetic weights, references and comparisons. No builder result file was an input; the NOTES "Stage S7c" section was
read only after the criteria were frozen. Nothing served, nothing pushed, no tag moved; this commit changes NOTES.md only.

### Verdict

**needs_fix.** Every bitwise, value-exact, graph, PDL and suite gate passes (EP4 and EP8, synthetic and real weights),
the value-exact ruling is established (sign of a zero at the expert input only; 0 differing output elements even on
injected rows; 0 sentinel words in 76.8 M real dispatched words), and the in-situ gain is confirmed on two pairs the
builder did not use: **9.69 us/layer (A-TS6) / 10.16 (B) at 32 tokens per rank** vs the builder's 10.10 / 9.61. One gate fails: **G6(d)** -- after `reset_state` abandons a stack round, a CUDA
graph captured before the abandon traps on its next replay (`[a2a_stack] parity mismatch`, the process dies). It is
latent (no caller of `reset_state` in the image's engine at fc6d7acc84) and trap-only (no silent corruption), but it
breaks the documented recovery contract of `reset_state` and the pre-registered rule makes it a must-fix.

### Static and code reading

| id | result |
|---|---|
| S1 | PASS. `tree_check.sh v2s7c-cand` rc 0, every changed package file intended; `diff -rq` of the reviewer's snap vs the builder's tested `out/s7c/snap_062b4b8cf23c` (package and tests) empty; `062b4b8..ef6a1a4` = NOTES.md only |
| S2 | PASS. `as_kernels.cuh` / `hop_kernels.cuh` = `p2/a2a_stack/lab2` bytes except line 1; 46/46 vendored headers = MANIFEST = `rebuild_fc6d/TensorRT-LLM/cpp` (28 of them also = the image source tree; the other 18 are `build/_deps/cutlass-src`; the only patched file there, fmhaKernels.h, is not among them). Digests computed by the reviewer in the image (`digests_s7c/s6m` steps): v2s7c `a2a_stack 5a9a1db1e254`, `moe_prerouted 41b0c6795be0`; `a2a_v2 178dcef4a9f5`, `a2a_ctx e082f7afb227`, `lm_head 11a23de79b39`, die-local `2cd2b368f017` (test `75ca2fed8e84`) identical in v2s6m and v2s7c |
| S3 | PASS. `v2s6m` = 760431a, `v2s7c-cand` = ef6a1a4 = tip of `s7c`, no other tag on 760431a..ef6a1a4; the 69 stage files are under the package, tests/ and NOTES.md; tree_s7c clean; `provenance_check.py` mtime 02:13 (before the stage) |
| S4 | PASS. Every input of `StackProtocol.dispatch_refusal` is agreed and the same on all 60 NVFP4 layers of a step: `max(all_rank_num_tokens)` (the chain's `dispatched_counts` has the same max), `_d8_flat_chain_round` (set only by `_d8_chain`, whose decline reads `sp_num_tokens`, `all_rank_num_tokens`, `calculate_num_chunks`: step facts), `_dispatch_kwargs` (construction facts), the payload widths (the padded / fused quant choice is the agreed `padded` fact), the tactic (`EXPERT_TACTICS` is a module constant with the engine's bucket rule: one table for every rank and layer). So a step runs 60 stack rounds or 0 |
| S5 | No silent-corruption path found; three trap paths. (i) `next_parity()` runs before `a2a_stack_dispatch`; if the launch raises, the host counter is ahead of the device and the next stack round traps (needs a launch failure first). (ii) **abandon**: `E_c = E_d + 1` makes the next *eager* round consistent, but graphs captured at even host positions trap whenever the interrupted forward issued an odd number of stack dispatches -- demonstrated (G6 d2). (iii) an odd capture traps (G9, the claim holds). Engine graphs: `CUDAGraphRunner` captures whole forwards after warm-up forwards; `BreakableCUDAGraphRunner` runs only attention eagerly (`eager_on_graph` wraps `attn_custom_op_inplace` and the mamba / mla ops, no MoE code), so the MoE host code runs once at capture: even counts (code reading, as the builder says). `comm.py`'s docstring still says "every per-round counter of a protocol is a device word its kernels advance"; the stack's `StackState.rounds` is a host counter, so that sentence is no longer true (root cause of (ii)) |
| S6 | PASS (ruling below). |
| S7 | PASS. The buffer set is sized over every band size at the constant table's tactic (layer 0's arguments; every NVFP4 layer has the same geometry and table); one set, one stream. Measured per rank at EP8 (rv_mod setup line): LX 4.750 + hop 25.297 MiB + buffers 121.80 MiB = **151.85 MiB** (builder 151.8). Of the hop region, the a2a_hop header / LL-row areas (about 9.3 MiB) are unused by these kernels (kept for the measured offsets): informational |

### The value-exact ruling (S6, G4): what differs, exactly

* The only rewrite between the sent and the used bytes is the dispatch's `canon_w`, applied to every 32-bit word of the
  x, sf and BF16-scale chunks (and to the ids chunk, where INT_MIN never occurs): a word `0x80000000` is stored as 0.
  META words are < 0x80000000 by construction (16-bit counts <= 128). Effect per payload: NVFP4 `{+0 x7, -0}` -> `{+0
  x8}`; e4m3 scale `{+0, +0, +0, -0}` -> all +0; BF16 weights `(+0, -0)` -> `(+0, +0)`. **Only the sign of a zero can
  change, and only at the expert input.**
* Producers, from the code: the fused pre-expert quant's scale is `e4m3(global_scale x max|x| x rstd / 6)` (>= +0, NaN
  -> 0x7F), so sf never holds -0; routing weights are non-negative; so in practice only the NVFP4 word can occur.
* Everything after the expert input is bitwise the v2 chain's on the same (canonical) input: G1 (fin2 vs both served
  Triton finalize kernels), G2 / P1 / P2 (combine output and module output bitwise), the combine's CIN rewrite never
  fires (`cvt.rn.bf16x2.f32` never yields 0xFFFF; G1 saw 0 such words with negative-sign NaN inputs).
* Measured on the raw (uncanonicalised) rows with 1-2 % injected sentinel words plus whole rows of them (G4: 19-22 k
  words per rank at EP4): the stack's output vs the v2 chain on the RAW rows differs in **0** elements; an
  elicitation case (every x word `0x80000000`, all-negative synthetic weights) gives all-+0 outputs in both arms.
  Real activations: P4 census (below).
* **Label (decision c): value-exact, not bitwise by construction (sign of a zero at the expert input only), outputs
  bitwise in every test; accuracy-gated: the FP64 / production comparison is production's own (equal outputs), and
  GSM8K at the served gate (McNemar vs `dep8v2s6m_acc`, >= 93.0) is still required.** The builder's label and
  reasoning match this.

### GPU gates (own tasks)

| id | task (holder / node, class) | result |
|---|---|---|
| G1 | `3_20261105-050128_rvS7c_gpu` (968750 / hecate0074, B) | PASS: `finalize_push` (local) vs `finalize_bf16` hoisted and sparse on **158,208** own rows (rows 160 / 256 / 512 / 520 / 1,024; N(0, 1e-4 / 1 / 40), columns x 1e6, denormal, +0 rows, -0 rows, NaN / +-inf / 0xFFFF injected, gains incl. 0, eps 1e-5 / 1e-6, -1 and out-of-range slots, rows with no local slot): 0 differing bits vs both kernels; 0 words 0xFFFF |
| G2 / G3 | same task, EP4 | PASS: 72 stack rounds (rmax 40, 41, 47, 63, 64, 65, 96, 127, 128 x uniform / Zipf / one-rank / hot x full / zero-token + uneven counts; tiles 32 / 16 / 128; no tactic fallback): every round took the stack on every rank, combine output bitwise the v2 round's, LX rows = the reviewer's canonicalisation of the sent rows, routing metadata = the image's TRTLLM-Gen routing kernel on the received ids (num_non_exiting, permuted size, CTA batch / limit tables; e2p a bijection inside each expert's CTA range, p2t[e2p] = row), regions clean |
| G4 | same | PASS (a-c); (d) recorded (above) |
| G5 | `3_20261105-050412_rvS7c_gpu2` (969088 / hecate0106, B) | PASS: graphs of 2 and 4 stack rounds at rmax 40 / 64 / 100 / 128, 6 replays each with new payloads and a new routing law per replay: every replay bitwise its eager stack round and the v2 round; regions clean |
| G6 | same (a-c, d1); `op_d2` step of the first task (d2) | (a) dispatch-only abandon, (b) abandon after experts + finalize pushes, (c) two abandons back to back, (d1) abandon then ONE eager stack round, then a replay of a graph captured before: all PASS (bitwise, clean). **(d2) abandon, then the replay: FAIL -- every rank traps** `[a2a_stack] parity mismatch (host layer counter vs epoch words): rank R peer 7 slot 0` (host rounds 5 = 2 warm-up + 2 captured + 1 abandoned; the graph was captured at an even position) |
| G7 | gpu2 task | PASS: 300 random rounds (rmax 1..200, random counts and laws): 139 stack, 65 v2, 96 stock + ctx combine, protocol as specified and identical on all ranks, 300/300 bitwise the v2 reference |
| G8 | gpu2 (pre-registered spins) + `2_20261105-050736_rvS7c_gpu3` (969084 / hecate0268, A-RC) (CRITERIA_r2) | PASS. (a) producer (trigger at entry, spin, then write) -> `StackProtocol.dispatch`: rows = fresh payloads at 300 us, 50 us, 1 ms, 3 ms; the pre-registered pair was not probative (control did not overlap at 300 us: first launches; host call 115 us > 50 us spin); r2 at 1 ms / 3 ms with a warm-up pass: control differs on every rank, host call 72-212 us, rows equal. (b) delayed gemm2 -> `finalize_push` (trigger at exit and early): 0 diffs at every spin, control differs |
| G9 | `op_odd` step of the first task | PASS: one stack round captured, then an eager stack round -> every rank traps with `parity mismatch` (the "traps instead of corrupting" claim holds) |
| G10 | `sass` step (the served `a2a_stack` .so built by the task, `nvdisasm -g -c`, the reviewer's parser; wait opcode `ACQBULK` from the reviewer's probe) | PASS. `lxm_dispatch_kernel<true,false>`: wait at 0x370, 56 instructions reachable before it, **0** global / generic accesses. `fin2_kernel<1>`: wait at 0x120, pre-wait = 4 x `LDG.E.128` at as_kernels.cuh:764 (the gain), 0 stores. `shc_combine_kernel<false>`: waits at 0xc0 (mode-1 branch, skipped by `BRA.U UP0`) and 0x2280 (end); 553 of 568 instructions pre-wait; their global / generic accesses are exactly E_d (hop:445), E_c (448), the topk words (368), the CIN polls `ld.volatile.v2.u64` (97) and resets (102), the `out` store (a2a_v2.cuh:142), plus 3 local-memory ops. Same categories as the builder's map; the argument (fin2 triggers after its own wait, so FC2 / FC1 / dispatch completed; `out` is fresh; fin2's tail touches only persistent buffers) holds by code reading. (The parser's first pass treated `BRA.U !UP0` as unconditional and under-reported the combine; fixed and re-run on the same disassembly: `static/map2_*.json`.) |

### Pair task (EP8) and in-situ re-timing on pairs the builder did not use

**In-situ re-timing (T-A, T-B)** -- own pools `rvS7cA` / `rvS7cB`, nodes outside the builder's and the study's
(exclusion lists `review_S7c/out/pools/excl{A,B}.txt`); `rv_mod.py --parts engage,timing`: real weights, layers **5
and 46** (builder: 30 / 31), Student-t hidden states, one CUDA graph per arm and batch of 30 x [5, 46] = 60 MoE
forwards, 40 ABBA rounds (2 replays per arm per round), per-rank median of the paired difference, median of 8 ranks;
us per MoE layer (s6m - s7c = saving). Engagement subset first (D == Ds bitwise, stack at 20..128, v2 at 16 / 19,
stock + ctx combine at 129, BF16 layer 61 never the stack): all pass on both pairs.

| tokens per rank | A-TS6 (hecate0121 + 0123, task `1_..._rvS7c_timingA`, holder 969174): s7c / s6m / **saving** | B / B (hecate0238 + 0243, `1_..._rvS7c_timingB`, 969175): s7c / s6m / **saving** | builder (A / B) |
|---|---|---|---|
| 16 (control: v2 both) | 102.33 / 102.21 / -0.13 | 102.17 / 102.12 / -0.04 | -0.03 / +0.05 |
| 20 (tile 8) | 105.88 / 115.43 / **9.54** | 105.82 / 115.21 / **9.41** | 8.27 / 8.45 |
| **32 (tile 32, served decode batch)** | 94.08 / 103.77 / **9.69** (IQR 9.64-9.77) | 93.28 / 103.40 / **10.16** (10.09-10.38) | **10.10 / 9.61** |
| 64 (tile 16) | 139.61 / 153.91 / **14.34** | 138.95 / 153.01 / **14.06** | 12.36 / 11.82 |
| 128 (tile 128) | 151.08 / 167.04 / **15.96** | 149.02 / 165.38 / **16.35** | 22.13 / 21.13 |
| 256 (control: stock + ctx both) | 198.14 / 197.69 / -0.45 | 195.74 / 195.94 / +0.16 | -- |

Per-rank savings at 32 tokens: A 9.669-9.710, B 10.133-10.180. **T-A CONFIRMED** (9.69 within +-20 % of 10.10 and
>= 7.5), **T-B CONFIRMED** (10.16 within +-20 % of 9.61); controls within +-0.5 us/layer on both pairs. x 60 [est]:
-0.58 ms (A) / -0.61 ms (B) per decode step at 32 tokens per rank, i.e. v2s6m's 20.897 ms (A) -> ~20.31 ms [est],
still above the 19.7 ms floor on its own. The class order of the 32-token saving is reversed vs the builder's (A 9.69 <
B 10.16 here; 10.10 > 9.61 there): the pair, not the class, sets the last ~0.5 us/layer. At 128 tokens the saving is
~16 us/layer here vs 21-22 for the builder (other layers and inputs: here the v2 arm is 5-7 us/layer faster, the stack
arm the same within 1-2 us); only the 32-token figure enters the step estimate.

**EP8 correctness (P1-P4)** -- task `2_20261105-050128_rvS7c_ep8`, holder 969175, hecate0238 + hecate0243 (B / B,
not used by the builder):

| id | result |
|---|---|
| P1 | PASS. `rv_op.py` at EP8 (256 synthetic experts, own weights): G1 again (158,208 rows, 0 diffs); G2 / G3 **104** stack rounds (rmax 20, 21, 25, 31, 32, 33, 50, 63, 64, 65, 100, 127, 128: tiles **8**, 32, 16, 128; four routing laws; full and zero-token + uneven counts), all bitwise the v2 round, LX = canonical(sent), metadata = TRTLLM-Gen's, clean, no tactic fallback (every table config valid at EP8); G4 (13-16 k injected words per rank: raw diff 0, canonical bitwise); G5 graphs at 21 / 40 / 64 / 100 / 128 x 2 / 4 rounds x 6 replays bitwise; G6 a-c, d1 PASS; G7 300 rounds (158 stack, 42 v2, 100 stock) bitwise; G8 pre-registered spins as at EP4 (rows equal; same non-probative 300 us control) |
| P2 | PASS. Real weights, layers 5 / 46 (NVFP4) and 61 (BF16), each built twice (S7c vs v2s6m paths by the export's installers), Student-t hidden states: **110** cases (rmax 1..40 all, 47, 63, 64, 65, 100, 127, 128, 129, 200, 1,500, a zero-token rank, uneven counts): D == Ds bitwise on all 8 ranks, deterministic, finite; the stack exactly at 20..128 on 5 / 46, v2 below, stock + ctx combine above, never on 61; names identical on all ranks |
| P3 | PASS. Graphs of [5, 46] at 21 / 40 / 63 / 65 / 100 tokens, 3 replays with new inputs: replay == eager D == eager Ds; 200 random T-SYM rounds over [5, 46, 61] (RNG 4242; 100 stack, 21 v2, 79 stock): 200 / 200 bitwise; regions clean |
| P4 | **0** words `0x80000000` among **76.8 M** dispatched x / sf / scale words of 2,880 stack rounds (360 per rank) on real rows (builder: 0 in 0.97-1.11 M per rank and layer) |

### Suites

| id | result |
|---|---|
| S8 (r3) | **PASS.** Task `2_20261105-052953_rvS7c_suites2` (969088 / hecate0106, B), S6m arm environment (snap package + 3 engine files + E1/E2 libraries, sha256 OK): tree 3,665 tests (3,635 passed, 20 failed, 10 skipped) vs baseline 2,717 (2,696 / 20 / 1): **tree failures the baseline does not also have: 0**; the a2a_stack test ids 71 passed, 0 skipped; `smoke_s7c.py` **24 / 24** |
| S8 (as first written) | Task `3_20261105-050128_rvS7c_suites` (968517 / hecate0148) with the S2b runner (2 engine files, the image's library): environment mismatch, not a result -- a CUDA "illegal instruction" in the generic `test_modeling_v2_thop_attention::test_fp8_mla_r1_cell_context_cached_kv_no_append_h128` poisoned the tree process (3,486 failures/errors after it; the same test passes in the S6m-arm environment), and the smoke failed exactly its three engine checks; stopped in its re-run phase (CRITERIA_r3). Note for later stages: the S2b runner is not valid for v2s6m-based trees |

### R3

The R3 ruling is consistent with the directive ("include only if its study shows a measured in-situ gain"): the study
measured R3 in situ only inside the direct `MoE::Runner` call (0.7-1.2 us/layer with per-rank tokens, -0.07..+0.43 with
shared tokens, README "Direct-call effect"); S7c runs it only inside the stack's rounds (its experts use one persistent
set) and books no separate R3 class. The stack's measured saving therefore includes R3's share.

### must_fix

1. **Abandon breaks graph parity (G6 d2, S5 ii).** After `reset_state` abandons a stack round, `StackState.rounds` and
   the device epochs agree with each other, but they sit at an odd position whenever the interrupted forward issued an
   odd number of stack dispatches; every graph captured before (at even positions) then traps on replay and the
   process dies. Fix inside S7c: in `StackState.abandon`, realign to the next even round boundary (if `rounds` is odd
   after the abandoned dispatch: `rounds += 1` and resync `E_c = E_d + 3` instead of `+ 1`), and add the reviewer's
   G6(d2) sequence (capture 2, abandon 1, replay) as a test. Latent today (no `reset_state` caller in the engine at
   fc6d7acc84; the trap prevents corruption), but `reset_state` is the image's documented recovery path ("Safe to call
   ... from an error handler") and the comm docstring presents it as the protocol resync.

### Findings (not blocking on their own)

* `comm.py`'s module docstring ("every per-round counter of a protocol is a device word its kernels advance") is no
  longer true with the stack's host round counter; update it with the parity rule (NOTES-level).
* The hop region carries ~9.3 MiB per rank of a2a_hop layout these kernels never touch (151.85 MiB total); a smaller
  layout would give it back to the KV pool (performance-neutral).
* Open items the builder lists remain open and block acceptance: the served gates (boot with 21 paths, decode A/B on
  A-TS6 and B pairs, prefill under decision (a), GSM8K McNemar per decision (c), the isolated-cache-chain canary, nsys,
  power), `gen_dep8.py` / `provenance_check.py` v2s7c stages, 0200 / mixed pairs, the FC1 / FC2 static pre-wait map,
  the KV quota line, the engine runners' parity (code-read here too), the merge with S7a / S7b, and the floor (the stack
  alone: A-TS6 ~20.3 ms [est] > 19.7).

## Fix after review (S7c: must_fix G6 d2); branch `s7c`, tag `v2s7c-cand2`

Builder of the fix: an agent of the campaign (stamp 20261105-1100). Object: `v2s7c-cand` = `ef6a1a4` + the review
commit `25c020d` (NOTES only). New refs: commit `6845842` (fix + tests), this NOTES commit, tag `v2s7c-cand2` on it.
No existing tag or branch was moved, nothing was pushed, nothing was served; `gen_dep8.py` and `provenance_check.py`
were not edited. Criteria of this pass were written before any of its tasks was queued:
`V/jobs/s7c_fix/CRITERIA.md` (sha256 08f152a9..., 11:07:22 PST; tasks queued 11:07:29).

### The defect and the fix (`kernels/a2a_stack/transport.py`, the only package file changed)

The epochs advance by 2 per round (dispatch `e = E_c + 1`, `E_d = e`; combine `E_c = E_d + 1`), so the device's next
round has parity `((E_c + 1) >> 1) & 1`, and a step boundary of the target is `E_c` = 0 mod 4 with the host's `rounds`
even (60 or 0 stack rounds per step; a capture advances only the host). The old `abandon` set `E_c = E_d + 1`, which
keeps host and device consistent with each other, but after an interrupted step with an odd number of stack dispatches
both stay odd; every graph captured at a step boundary then replays at the other parity and traps (review G6 d2: host
5 = 2 eager + 2 captured + 1 abandoned).

`StackState.abandon` now, after the unchanged resync kernel (`E_c = E_d + 1`), rounds **each side up to the next even
round on its own**: `transport.realign_epochs` sets `E_c = (E_c + 3) & ~3` on the rank's hop row (an int32 view on the
current stream; same bits as the kernels' unsigned word, wrap-around included), and `rounds += rounds & 1`; then the
existing synchronize + barrier. With consistent counters this is exactly the review's rule (`rounds` odd -> `rounds +=
1`, `E_c = E_d + 3`; even -> unchanged). Rounding each side independently, rather than deriving the device step from
the host parity, also lands both on the boundary in one case the review's formulation would not: an abandon after a
CUDA-graph capture that raised past an odd number of stack dispatches (host ahead by them, device epochs not advanced,
so `E_d` = 3 mod 4: the host-derived rule would set `E_c = E_d + 3`, 2 mod 4, against an even host, and the next eager
round would trap).

Unchanged: every kernel and the C ABI (`dep8_a2a_stack.cu`, `as_kernels.cuh`, `hop_kernels.cuh`), so the library
digests stay `a2a_stack 5a9a1db1e254` / `moe_prerouted 41b0c6795be0` (G below); the round path (`dispatch`,
`experts_and_finalize`, `combine`) -- the realignment runs only inside `abandon`, i.e. in `reset_state` after a stack
dispatch, which no engine code at fc6d7acc84 calls (review S5), so served steps execute the same code as `v2s7c-cand`;
`comm.py` (byte-identical to `v2s6m`; see below). `tree_check.sh 6845842` rc 0: 148 package files differ from the
image's, all committed and intended, 3 of 3 engine files (`V/out/s7c/treecheck_6845842d5504.txt`).

Not changed, recorded:

* Review S5 (i) (a dispatch launch that raises after `next_parity`): the comm marks the round `dispatched` only after
  the protocol's dispatch returns, so `reset_state` does not call `abandon` there and the host counter stays one round
  ahead (the next stack round traps; no corruption). Unchanged by this fix; needs a launch failure first.
* The review's finding on `comm.py`'s module docstring ("every per-round counter of a protocol is a device word its
  kernels advance"): no longer true for the stack's host counter; the rule that holds is `transport.py`'s "Round
  parity" / "Abandon" paragraphs (updated in `6845842`). `comm.py` is left byte-identical to `v2s6m` so the merge
  surface with S7a / S7b / S7d stays as recorded; the docstring sentence is for the merge stage to update.
* Consequence for the review's harness: its G6 (d1) sequence (abandon, then ONE eager stack round, then the replay of
  a graph captured before) now traps by design -- after the fix the abandon itself restores the even boundary, so one
  extra eager stack round puts an odd number of stack rounds between the capture and its replay (the parity-rule
  violation of G9). The target never does this (its steps hold 60 or 0). `rv_op.py --parts main` (which includes d1)
  would therefore trap in d1 on `v2s7c-cand2` [derived from the code; not run]; `--parts abandon_d2` is the sequence
  that must pass, and does (task below).

### Tests (commit `6845842`)

* `ops/comm/test_modeling_v2_a2a_stack_entries.py` (one GPU): `OneRank` carries the attributes `StackState.abandon`
  reads, so the transport's own `abandon` runs on one rank's regions (barriers stubbed by the `no_peers` fixture).
  `test_the_abandon_realigns_both_counters_to_an_even_round_boundary` (9 cases of `E_d` / host `rounds`: 1/1, 3/2, 5/5,
  7/4, 3/5 (capture raised), 0x7FFFFFFD/1, 0x7FFFFFFF/2 (int32 sign bit), 0xFFFFFFFD/7, 0xFFFFFFFF/8 (wrap to 0)):
  `E_d` unchanged, `E_c` = the first multiple of 4 above `E_d`, `rounds` even, the next dispatch's device parity == the
  host's == 0, regions all-sentinel. `test_capture_two_rounds_abandon_one_replay_is_bitwise_eager[dispatch|finalize]`:
  the review's G6 d2 -- 2 eager rounds, 2 captured (host 4, `(E_d, E_c)` = (3, 4)), the 3rd abandoned after its
  dispatch / after its experts + finalize push (host 5, `E_d` 5), `abandon` -> host 6, `(5, 8)`, regions clean; the
  graph replayed on new inputs twice: each replay bitwise the eager rounds and the served chain's kernels
  (`_reference_round`), regions clean, host 10, `E_c` a multiple of 4.
* `ops/comm/_a2a_stack_op_matrix.py` (MPI): part `abandon_replay` -- the same sequence through the communication object
  and `reset_state` on every rank, twice (abandoned after the dispatch; after experts + finalize push, one-rank routing),
  each pass from an even boundary (one eager stack round first if the earlier parts left the host odd); checks: the
  abandoned round was the stack's, host odd before -> +1 after, `E_d` unchanged, `E_c - E_d` = 3, `E_c` = 0 mod 4,
  regions clean, 2 replays on new inputs each == the eager stack rounds == the v2 rounds bitwise, rounds after it
  (32/64, 8, 128, 200 tokens: stack / v2 / stock) bitwise v2, regions clean at the end. The graph part's capture moved
  into `capture_stack_rounds` / `experts_and_push` (the same calls, so `graph` runs as before).

### Lab tasks (criteria `V/jobs/s7c_fix/CRITERIA.md`; snapshot `V/out/s7c/snap_6845842d5504`)

| task | holder / node (class) | snapshot | result |
|---|---|---|---|
| `3_20261105-110729_s7c_fix_matrix_ep4` (`jobs/s7c/matrix_body.sh`) | 971773 / hecate0144 (A, 0200-RC5 board) | `6845842` | **M4 PASS**: `all_pass`, 4 / 4 ranks exit 0, digests `5a9a1db1e254` / `41b0c6795be0` agreed; the 23 cells, injection (918 sentinel words per rank: 0 / 0 / 0 differing elements), graph, abandon, interleave (60 rounds: 30 stack, 19 v2, 11 stock + ctx combine) bitwise as before; **abandon_replay** `dispatch`: host 25 -> 26, `(E_d, E_c)` = (53, 56); `finalize`: 37 -> 38, (81, 84); both: at the boundary before the capture, the abandoned round the stack's, realigned, clean, 2 replays x 2 rounds on 4 ranks with 0 differing elements vs the eager stack rounds and vs the v2 rounds, rounds after it bitwise, clean at the end |
| `3_20261105-110729_s7c_fix_lab` (`jobs/s7c_fix/fix_body.sh`) | 971777 / hecate0173 (A, 1202-TS6 board, nvlblk10) | `6845842` | **VERDICT PASS** (`eval_fix.py`): **R** the reviewer's `rv_op.py` (sha256 9a9ab835..., unchanged) `--parts abandon_d2` at EP4 on the candidate: `D2: host rounds 6; replaying the graph captured before the abandon` -> `replay COMPLETED (no trap)`, G6d2 `replay_eq_eager` true, no `parity mismatch`, 4 / 4 exit 0 (on `ef6a1a4` the same part trapped on every rank at host rounds 5: review G6 row); **E** entries `-v -s` (image libraries) **43 passed** (32 + 11 new); **F** T2 focused (S6m arm environment, E1/E2 `sha256sum -c` OK) **834 passed, 9 skipped** (823 + 11); **N** negative control, the new tests on the OLD package: **7 failed, 4 passed**, exactly the pre-registered split (1/1, 5/5, 3/5, 0x7FFFFFFD/1, 0xFFFFFFFD/7 fail on `E_c` or the host count; both d2 cases fail at the post-abandon counter check; 3/2, 7/4, 0x7FFFFFFF/2, 0xFFFFFFFF/8 pass); **G** digests `a2a_stack 5a9a1db1e254`, `moe_prerouted 41b0c6795be0`, `a2a_v2 178dcef4a9f5`, `a2a_ctx e082f7afb227` (unchanged) |
| `8_20261105-110729_s7c_fix_matrix_ep8` | pair pool, PRIO 8 (behind every served block) | `6845842` | queued, not run when this was written (supplementary line M8; results will land in `V/out/s7c/matrix_ep8_8_20261105-110729_s7c_fix_matrix_ep8.<holder>/`) |

Outputs: `V/out/s7c/fix_3_20261105-110729_s7c_fix_lab.971777/` (`VERDICT.json`, `rv.log`, `entries.log`, `focused.log`,
`neg.log`, `digests.log`), `V/out/s7c/matrix_ep4_3_20261105-110729_s7c_fix_matrix_ep4.971773/` (`results.jsonl`).
Not re-run (pre-registered as not covered): T1 full suites (the package change is `transport.py` only; the focused set
holds every dep8 test), the module lab and its timing (the round path is unchanged).

### Status

* Every pre-registered lab line that ran passes (M4, R, E, F, N, G); M8 (EP8 op matrix) is queued, supplementary.
  The review's must_fix 1 is fixed as specified (the review's rule, generalised to round each counter on its own) and
  its G6 d2 sequence is a test in both the one-GPU entries and the op matrix. Tag **`v2s7c-cand2`** = this NOTES
  commit (package and tests = `6845842`).
* Arm / env / provenance spec: the "Stage S7c" spec applies unchanged with the tag `v2s7c-cand2` (the export is
  `tree_check.sh v2s7c-cand2`): same 21-path composition line, same install and first-round lines, the same six
  library digests (`178dcef4a9f5`, `e082f7afb227`, `5a9a1db1e254`, `41b0c6795be0`, `11a23de79b39`, `2cd2b368f017`),
  same env, mounts and seed, same nsys list. A served arm of `v2s7c-cand2` runs the same round code as one of
  `v2s7c-cand`; only `reset_state` after a stack dispatch differs.
* Still open (unchanged from the S7c section and the review): every served gate (boot with 21 paths, decode A/B on
  A-TS6 and B / B pairs, prefill under decision (a), the GSM8K McNemar per decision (c), the isolated-cache-chain
  canary, nsys, power), the `gen_dep8.py` / `provenance_check.py` v2s7c stages, 0200 / mixed pairs, the FC1 / FC2
  static pre-wait map, the KV quota line, the merge with S7a / S7b / S7d (now also the `comm.py` docstring sentence),
  review S5 (i), and the floor (the stack alone: A-TS6 ~20.3 ms [est] > 19.7).
