# dep8_v2 dev tree: the modeling_v2 DEP8 target, stage S0 (S0a + S0b + S0 fix), on branch `s1` stage S1, on branch `s2a` stage S2a (tag `v2s2a` after the S2a fix), on branch `s3` stage S3 (tag `v2s3` after the S3 review fix), on branch `s23` the S2a + S3 merge (tag `v2s23-cand`), on branch `s7a` stage S7a swa_persist (tag `v2s7a-cand`, last section)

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

## Stage S7a: swa_persist, the sliding-window decode layer as one kernel (DESIGN 3.1 #21; branch `s7a`, tag `v2s7a-cand`)

Worktree `V/tree_s7a`, branch `s7a`, from tag `v2s23` (`f277be5`). Written 2026-11-05 by the S7a stage (orchestrator stamp
20261104-2350). The lever is `V/p3/L2_swa_persist` (README, CRITERIA, the booked arm `confirm2/swaf.cu` sha256
`4029385b...`, critic REPORT). Statements are read from the source, the logs or the files named; "[est]" marks an estimate
and "[derived]" what is worked out from source without a run showing it. Nothing here is a served result.

### Commits

| commit | what |
|---|---|
| `9ccbdda` | op `ops/attention/swa_persist.py` (entry: `__call__`, `reference`, `is_valid`, 11 `CELLS`, `ARCHS={SM_107}`) + JIT library `ops/attention/_swa_persist/{swaf.cu,library.py}` + op tests (`ops/attention/test_modeling_v2_swa_persist.py`, `_swa_cases.py`) |
| `2865c22` | fast path `swa_persist`: `kernels/swa_persist/layer.py` (`LayerSwaf`, the shared workspace, engagement counters), `attention.Dep8Attention.forward` / `preprocess_qkv` / `_attn_impl`, `layers.install_swa_persist`, `dispatch` (FastPath, preconditions), `DEP8_PATHS` += `swa_persist`, module tests (`test_modeling_v2_dep8_swa_persist.py`), the dispatch test's pinned composition |
| `3ead588` | the periodic engagement line (asynchronous device-counter read, no synchronization) |
| `0dc46f2`, `df4ea1e`, `9f07c50` | tests only: the windowed-manager parity setup (dev tasks 1 and 2), the delayed-producer test (pool clone before the producer; its no-wait control asserted at 300 us), the windowed test's wording (it claims only what it checks) |
| this NOTES commit | tag `v2s7a-cand` |

### The kernel: the study's k_swaf, ported

`ops/attention/_swa_persist/swaf.cu` is `confirm2/swaf.cu` (the booked arm) with exactly three changes (diff in the file
header; arithmetic, work split, data path, merge protocol unchanged statement for statement):

1. **No batch is refused (critic condition 1 and 2).** The study's piece table held `kMaxP = 8` pieces per CTA; a CTA with
   more set an error flag and wrote nothing for its range. The port holds 320 and fills the table in place (the study built
   it in per-thread arrays, then copied; same processing order: split pieces first, then whole ones in unit order).
   - Bound: a CTA's pieces <= its unit range <= `max(2 * maxpages, ceil(B * 16 * maxpages / grid))` (G' = min(grid,
     max(1, N / maxpages)) makes every range < 2 maxpages units unless G' = grid). 314 at B = 64, maxpages 65, grid 212;
     157 at B = 32. The C ABI launcher checks the bound against the table (`dep8_swaf_pieces_bound`) and refuses to launch
     otherwise; a CTA that would exceed the table executes `__trap()` (unreachable).
   - So the cross-CTA counters can never be left set (condition 2 "or refusal made impossible"): both CTAs of a split
     item always run, the second arriver resets the counter.
2. **A device launch counter**: CTA 0's merge warp adds 1 to `Params::launches` after its `griddepcontrol.wait` (a
   post-wait store), so every launch, CUDA-graph replays included, is counted on the device.
3. **C ABI** (`dep8_swaf_launch` with a `SwafArgs` block, bound by ctypes, sizes checked at bind) instead of a torch
   extension; the test-only entries (norm-gate epilogue alone, the delayed PDL producer, the no-wait flag) only in the test
   build (`-DDEP8_SWAF_TEST_KERNELS`); the served build defines `SWAF_NO_TEST_PATHS`.

Built with the study's flags `-O3 -std=c++20 -lineinfo -Xptxas=-v -gencode=arch=compute_107a,code=sm_107a` (+ the define),
`torch.utils.cpp_extension.load(..., is_python_module=False)`, library name `musespark_open_dep8_swa_persist_sm107a_<digest>`
(digest over source and flags: served `3aba1ae544fe`, test `e3b250c33b20`). Resources of the served `k_swaf<4>` (dev task 1):
80 registers (the study's: 80), 8 B local, 15,360 B static (study 7,168: the larger piece table) + 207,360 B dynamic shared
memory = 222,720 B, under the 232,448 B per-block opt-in; one CTA of 672 threads per SM. `library.check_kernel` refuses a
build that does not fit that launch.

### Why "refusal impossible" and not a host check with an S1 fallback (decision)

The critic's condition 1 names two remedies: an exact host-side check of pieces per CTA with the S1 path as fallback, or
routing only when every window has >= 64 pages, "decided per step from metadata only". Neither can work inside a decode
CUDA graph: the graph captures one kernel choice at capture time and is replayed on every later pure decode step of its
batch size, with whatever KV lengths those steps have, without running host code. A host check would either keep the S1
path in every graph (losing the gain) or freeze k_swaf into graphs that later replay a refused batch (unwritten rows). So
the kernel itself must take every batch; with that, the host check is unnecessary. The exact host replay of the split is
kept as the test oracle (`swa_persist.pieces_per_cta`, the kernel's integer arithmetic), and the launcher checks the
analytic bound.

### The fast path (`kernels/swa_persist/layer.py`, `attention.Dep8Attention`)

- **Installed** (`layers.install_swa_persist`, construct hook, after `global_decode_splitkv`; `depends_on` =
  `preattn_prep`, `attention_norm_gate`) on the 46 sliding-window layers: every layer checked first
  (`layer_refusal`: sliding, GPT-J RoPE, window 2048, TRTLLM backend, 128/16 heads of 64, output gate, QKV projection
  18,432 wide BF16, output projection input 8,192, `preattn_prep` and `attention_norm_gate` installed, the prep's and
  norm-gate's own refusals), then the library built, loaded, checked against the launch and its shared-memory limit set,
  and the device workspace allocated (zeroed: `ws` 2.16 MB, `cnt` 512 int32, the launch counter), refusals agreed over the
  TP group (`dispatch.agreed_install`), as the S3 head library and S6a's die-local library are loaded.
- **Decided in `forward`, once per call, from the live metadata** (`LayerSwaf.plan`):
  - inside a breakable prefill graph (capture or replay, `is_in_breakable_cuda_graph()`) never: the layer runs the S1 path
    exactly as at S23 (bucket-pure, DESIGN 2.5 a: the decision is the constant "S1" for every bucket);
  - otherwise the fused path takes a pure decode step on this rank: no context row, one token per request, 1..32
    requests, beam 1, no speculation / extra KV tokens / cross attention / helix, no LoRA or mrope, int32 positions, the
    V2 pool in its shared page-index layout with 32-token pages and a window kept >= 2,048 (the manager's window for the
    layer is 2,048, reuse-extended, or none), FP8 KV scale 1 (read once, eagerly), BF16 attention output;
  - every other call: the S1 path (`preattn_prep` + the built-in attention op + `attention_norm_gate`), bitwise S23's.
- **The fused call**: `forward` stores the plan on the module for that call only (set and cleared inside `forward`);
  `preprocess_qkv` hands the raw projection through (gate None, so no output gate runs after the attention),
  `_attn_impl` launches `k_swaf` with the layer's positions (`position_ids`, as the S1 prep), the RoPE table, the KV view
  (`global_decode_splitkv`'s view rule) and the block-offset rows of the layer's pool, and returns the output
  projection's input `[B, 8192]`. Qkv projection and output projection are the module's own (dense_gemm_table's at
  1..32 rows).
- **Decode CUDA graphs**: captured from a pure decode step, so the fused path is in every decode graph; replays take any
  KV lengths (the kernel refuses no batch). The kv scale is read in the engine's eager warm-up forwards before capture.
- **Workspace**: one per device, shared by the 46 layers (as in the study's chain): each launch reads and writes it after
  its `griddepcontrol.wait`, and every launch leaves the counters zero.
- **Numerics boundary (DESIGN 2.5 e)**: a request's decode row is computed by `k_swaf` on pure decode steps outside a
  breakable prefill graph and by the S1 path on mixed steps and breakable-prefill replays. Not bitwise between them:
  probabilities f16 in k_swaf, e4m3 in the S1 FMHA; the e4m3 Q and the appended K/V bytes are identical on both.
  Within `k_swaf` a row is not batch-invariant either: "S7a fixes after review", Finding 1.

### Composition, install / engage / decline lines

`DEP8_PATHS` = S23's 15 + `swa_persist` = 16, in `FAST_PATHS` order: adp_context_admission, preattn_prep,
attention_norm_gate, global_decode_splitkv, **swa_persist**, flat_moe, router_bf16x3, fast_route, preexpert_quant,
router_pool_overlap, expert_tactics, finalize_in_workspace, static_expert_placement, dense_gemm_table, fused_softcap,
vocab_parallel_head. Construct install order: preattn_prep, attention_norm_gate, global_decode_splitkv, swa_persist,
the MoE installers, dense_gemm_table; head: fused_softcap. Preconditions gained `swa_persist` in `needed_by` of: KV cache
manager V2, TRTLLM attention backend, FP8 KV cache, JIT toolchain (ninja + nvcc). No new env flag.

Log lines (INFO unless stated; `[musespark_open]` prefix):
- composition [derived]: `sm107 dep8 on two nodes of 4 in one NVLink domain, speculation none: 16 fast paths:
  adp_context_admission, preattn_prep, attention_norm_gate, global_decode_splitkv, swa_persist, flat_moe, ...,
  vocab_parallel_head` (smoke_s7a pins the describe text);
- install, once per rank: `dep8 swa_persist installed: the pure decode steps of the 46 sliding-window layers [...] at 1..32
  requests run one k_swaf launch each (prep, K/V append, window attention, norm-gate) outside breakable prefill graphs,
  else the S1 path; library musespark_open_dep8_swa_persist_sm107a_3aba1ae544fe.so (sources 3aba1ae544fe), k_swaf<4> 80
  registers, 8 B local, 15360 B static + 207360 B dynamic shared memory, ring 32, 4 producer warps, flags 3, at most 320
  pieces per CTA`;
- engage: `dep8 swa_persist engaged on this rank: captured into a decode CUDA graph at batch B` (once per batch size) and
  `... an eager pure decode step at batch B` (once);
- engagement, every 60 s of eager forwards: `dep8 swa_persist engagement on this rank: device_launches_at_previous_line={0: N}
  eager_launches=E captured_layer_batches=B:n,... s1_path_calls=reason:n,...` (N = launches on the device, 46 per engaged
  decode step); a final one with `device_launches=` at interpreter exit when the process exits normally;
- decline (WARNING, once per reason): `dep8 swa_persist declined on this rank (a pure decode step it does not take; the S1
  path runs): <reason>` (`batch_above_32`, `not_one_token_per_request`, `beam_cross_helix_or_speculation`, ...); layout
  (WARNING once): `the KV cache layout is not the shared-page-index V2 pool ...`; refusal at install: `dep8 swa_persist cannot
  serve layer L: ...` (ValueError, agreed).

### Tests (in the tree)

- `ops/attention/test_modeling_v2_swa_persist.py` (op, one GPU): every CELL (served shape at 141.6k, page-boundary and
  slot cases, the three batches the study refused, 32 one-page windows (74 pieces on a CTA), L = 1, window-edge mix):
  appended bytes bitwise the reference's and nothing else written, e4m3 Q bitwise (test build), every row written and
  finite, rel-L2 vs float64 within the derived band ((1 + 2^-10)(1 + 2^-8)^4 - 1), counters zero, launch counter + 1;
  the piece table vs 3,000 random batches and the bound; the refused cells really exceed 8 pieces; a shared workspace
  through a refusal-prone sequence equals fresh workspaces and stays zero; NaN tails; determinism; a CUDA graph replayed
  12 times with new projections and growing lengths (12 page crossings) bitwise eager; the epilogue bitwise
  `norm_gate_retiled` (zero / NaN / Inf / saturated heads); the delayed PDL producer (equal with the wait at 50 and 300
  us; the no-wait control must differ at 300 us); the guard.
- `test_modeling_v2_dep8_swa_persist.py` (module, one GPU, real `MuseSparkOpenAttention` sliding-window layer, random
  weights, FP8 KV, real `KVCacheManagerV2`): install only on sliding-window layers, refusal before any change, depends;
  `module.forward` fused vs S1 (the fast path off for the call): appended bytes bitwise, output-projection input vs float64
  not above S1 (pooled and worst request) at B 32 lab L / production L, B 1, B 7, the critic's batches, and on a manager
  given the layer's 2,048-token window (as served; every window page names an entry of the pool view); context step,
  breakable-graph context and B = 33 take the S1 path; a decode CUDA graph of `module.forward` replays bitwise the eager fused forward and the device counter counts
  replays; determinism.
- `test_modeling_v2_dep8_dispatch.py`: the pinned composition gains `swa_persist`.

### GPU results (pool `lab`; outputs under `V/out/s7a/`)

**Dev task 1 `4_20261105-000731_s7a_dev`** (holder 967460, hecate0132, class A 0200-RC1, commit `2865c22`):
- lab (`V/jobs/s7a/lab_s7a.py`, port vs the study's `confirm2/swaf.cu` built as the study built it):
  - parity on 55 cases the study accepts (its 5 C1 cases x 3 seeds at production L + 40 random accepted batches, B 1..32,
    pieces <= 8): output, appended pool bytes, e4m3 Q and pre-norm attention **bitwise equal** between study, port test
    build and port served build in **55/55**;
  - refused batches (8): the study set its error flag in all 8 and left 1-32 rows unwritten and 0-6 counters set; the
    port wrote every row (rel-L2 vs float64 0.26-0.32 %), left 0 counters, its pool bytes equal the reference's, and every
    row the study did write is bitwise the port's;
  - stale counter (24 trials): the study's refused launch left a counter set in 24/24; its next served-batch launch on that
    workspace differed from a fresh-workspace launch in 1/24 and left a counter set in 24/24 (the set counter
    perpetuates). The port: 0/24 and 0/24;
  - timing (graph of 20 launches, B = 32, ABBA x 10): lab L study 19.038 vs port 18.997 us; production L 19.055 vs
    19.026 us (port - study -0.03..-0.04 us/launch, within the spreads);
- SASS (served `.so`, `cuobjdump` + `nvdisasm -g`, `jobs/s7a/sass_prewait.py` = the study's tool): `k_swafILi4E` 5,592
  instructions, ACQBULK at 0x4d70 and 0x97d0; **0 pre-wait stores**; pre-wait loads LDG 5 (`seq_lens`, lines 291/304),
  LDG.CONSTANT 2 (block table, line 390), UBLKCP 6 and LDGSTS 24 (KV pool): the study's map (3 + 2 LDG, 6 UBLKCP, 24
  LDGSTS);
- focused: 270 passed, 1 failed (the windowed-manager test's setup, fixed in `0dc46f2` / `df4ea1e`); smoke 24/25 (check 9
  pinned the S23 installer list; `smoke_s7a.py` updated).

**Dev task 2 `2_20261105-001426_s7a_dev2`** (holder 967476, hecate0198, class A 1202-TS6, commit `0dc46f2`): lab PASS
(parity 55/55, refused and stale identical to task 1, timing lab L 18.860 vs 18.817 us, production L 18.887 vs 18.845 us),
smoke 25/25, SASS as above, focused 270 passed / 1 failed (the windowed manager's max_tokens below max_seq_len clamped
max_seq_len and so the block-offset rows; fixed in `df4ea1e`); the delayed-producer no-wait control now differs at 50 and
300 us (task 1's equal control was the test's own pool clone between producer and kernel).

**Dev task 3 `2_20261105-001641_s7a_dev3`** (holder 967493, hecate0144, class A 0200-RC5, commit `df4ea1e`): **VERDICT PASS**
— focused **271 passed** (62 s, both library builds included), lab PASS (parity 55/55; stale and refused as task 1; timing
as task 2), smoke 25/25, SASS 0 pre-wait stores. Piece table: at most 96 pieces on one CTA over 3,000 random batches
(bound 157 at 32 requests, table 320). Delayed producer: equal with the wait at 50 and 300 us, no-wait control differs at
both. Windowed manager (window 2,048 given): 4,158 window page entries all inside the pool view, 0 entries before the
windows outside it (so whether those are backed was not established); parity: B 32 at 141.6k S1 0.810 / 0.952 %,
swa_persist 0.334 / 0.343 %; L = 100 among 31 long S1 0.816 / 0.953 %, swa_persist 0.334 / 0.343 %.

Module parity (focused; the full-retention RESULT lines are identical in dev tasks 1, 2 and 3; output-projection input
rel-L2 vs float64, pooled / worst request):

| case | S1 path | swa_persist |
|---|---|---|
| B 32, L 2,100..2,131 | 0.807 / 0.918 % | 0.334 / 0.343 % |
| B 32, L 141,616..141,647 | 0.803 / 0.920 % | 0.335 / 0.342 % |
| B 1, L 141,632 | 0.543 % | 0.335 % |
| B 7, slot cases | 0.780 / 0.839 % | 0.334 / 0.338 % |
| L = 100 among 31 long | 0.819 / 1.008 % | 0.335 / 0.345 % |
| L = 512 among 31 long | 0.811 / 0.900 % | 0.334 / 0.345 % |
| four short among long | 0.806 / 0.960 % | 0.334 / 0.342 % |
| L = 1..32 | 0.818 / 1.005 % | 0.328 / 0.341 % |
| B 1, L 33 | 1.132 % | 0.333 % |


**Suites task `3_20261105-001641_s7a_suites2`** (holder 967476, hecate0198, class A 1202-TS6, snapshot of `df4ea1e`;
`jobs/s7a/suites_body.sh` = `jobs/s2b/run_suites_task.sh` with `SMOKE_SCRIPT=smoke_s7a.py`): **VERDICT PASS**.
- Baseline (pristine package + pristine-export tests, `_torch/modeling_v2` + `_torch/executor`): 2,717 tests, 2,695 passed,
  21 failed, 1 skipped. Tree: 3,416 tests, 3,385 passed, 21 failed, 10 skipped.
- **Tree failures the baseline does not also have: 0.** The 21 are the same ids in both arms (the two 4-rank comm op
  matrices, 14 gpt_oss mxe4m3/mxe2m1 MoE-runner tests, the qwen4_exp qsa / GDN tests).
- Tests only in the tree: 699, 690 passed, 9 skipped (the 8-rank head cells), 0 failed. Smoke `smoke_s7a.py` 25/25.
- The tag's tests differ from `df4ea1e`'s only by `9f07c50` (docstring and print wording of one test; `git diff df4ea1e
  9f07c50` = 1 test file); the package is identical (`git diff df4ea1e 9f07c50 -- tensorrt_llm` is empty).
- The first suites task `5_20261105-000731_s7a_suites` (holder 967474, commit `2865c22`) is superseded: 1 tree-only
  failure (the windowed-manager test's setup, fixed in `df4ea1e`), smoke 24/25 (check 9's old pin).

### tree_check

`R/tools/tree_check.sh df4ea1e`: rc 0, "67 package files differ from the image's, all committed and intended; 2 of 2
declared engine files changed" (`V/out/s7a/static/tree_check_df4ea1e.txt`): S23's 61 + the 6 new files
(`ops/attention/_swa_persist/{__init__,library}.py`, `swaf.cu`, `ops/attention/swa_persist.py`,
`kernels/swa_persist/{__init__,layer}.py`); `attention.py`, `layers.py`, `dispatch.py`, `modeling.py` were already in S23's
list. No engine file changed by S7a. Re-run on the tag: `V/out/s7a/static/tree_check_v2s7a-cand.txt`.

Task ledger: `V/out/s7a/TASKS.tsv`.

### Long-context accuracy harness (critic condition 3)

`V/jobs/longctx_acc/` (README, `longctx_gsm8k.py`, `compare.py`, `mock_server.py`, `smoke.sh`, `task_smoke.sh`): every
GSM8K test question exactly as `tools/acc/gsm8k_eval.py` asks it, after an 8,192..16,384-token prefix drawn
deterministically from the AgentX tool token pool (`R/agentx_pool/agentx_tool_pool.npy`) and a separator, as token-id
prompts; paired by a per-question SHA-256 manifest; `compare.py` gives strict / flexible accuracy and the exact McNemar p.
Smoke task `3_20261105-001152_longctx_smoke` (holder 966742): **PASS** — 1,319 prompts of 8,840..17,047 tokens (mean
13,058.5), manifest digest `07b1a6ab...` identical over two builds; three mock arms through the real HTTP path, all
requests well-formed; A vs A again identical (p = 1), A vs B paired (6 vs 3 discordant, p = 0.508); a run with other
prompts refused.

### Arms, env, provenance (spec for the gates step; `gen_dep8.py` and `provenance_check.py` not edited)

- Arms `dep8v2s7a_{probe,gen,gen_rep,ctx,ctx_rep,acc,canary_iso}`: `dep8v2s23_*` with the export of `v2s7a-cand`
  (`R/tools/tree_check.sh v2s7a-cand <cache/<tag>/v2tree>`; after the review fixes `v2s7a-cand2`, the same package);
  same env as v2s23 (no flag added or removed), same seed
  `cache/_tuned/dep8_v2s23_seed.json` (`790d6d68...`), same mounts (the package and the two engine files :ro). The JIT
  library builds at construction into the per-arm `/root/.cache` (`cache/<tag>/dotcache/torch_extensions`, as the S3 head
  library); compile measured inside the dev tasks' focused runs (both builds of the library in a 61 s test run). Pair
  references: `dep8v2s23_*` on the same pair (the S1 path on the SWA layers), back to back.
- The acc arm runs `gsm8k_eval.py` (strict >= 93.0, McNemar vs `dep8v2s23_acc`) and then
  `python3 /longctx_acc/longctx_gsm8k.py "$SERVER_URL" /logs/longctx_acc` with `V/jobs/longctx_acc:/longctx_acc:ro` mounted
  (McNemar vs the same harness on `dep8v2s23_acc`, p >= 0.05; absolute accuracy reported) — user decision (c).
  With the review fixes, the S7a acc arm also has the `sleep 65` before the harness and the triggers T1-T3 after it,
  as specified in "S7a fixes after review", Finding 2.
- Provenance (DESIGN 6.8): the 16-path composition line on all 8 ranks; the install line above once per rank with digest
  `3aba1ae544fe`, `80 registers`, `207360 B dynamic`, `at most 320 pieces`; on gen arms at least one `engaged on this rank:
  captured into a decode CUDA graph` line per rank; no `swa_persist cannot serve`, no `declined` with reason other than
  `batch_above_32` on gen arms, no `KV cache layout is not` line; env = v2s23's; nsys (gen_g): `k_swaf<4>`
  (`_ZN12_GLOBAL__N_16k_swafILi4EEEvNS_6ParamsE`) 46 per decode step per rank, and on pure decode steps no
  `fmhaSm100fKernel_...SlidingOrChunkedCausal...`, no `applyBiasRopeUpdateKVCacheV2` and no `_preattn_prep_kernel` /
  `_norm_gate_retiled_kernel` on the sliding-window layers (they remain on context / mixed / breakable-prefill steps and
  on the 16 global layers' prep and norm-gate); accuracy arms: the engagement lines' `device_launches` / 46 against the
  rank's decode iterations, gated by the pass line n_r / N_r >= 0.50 on every rank, with the bracket procedure of "S7a
  fixes after review", Finding 2.

### Expected decode delta vs `v2s23` [est]

- Gross (L2 lab chain, 46 layers, B = 32, PDL, dense neighbours; the S1 SWA path there is S23's: the catalog prep,
  thop, `norm_gate_retiled`): class A -331.1..-343.0 us/step with S1 neighbours (8 GPUs, median -335.2), -327.0 / -342.2
  with S23 neighbours (rowk qkv); class B (critic, hecate0258) -318.9 / -332.7. The port is the same kernel at the same
  speed (isolated 19.00 vs 19.04 us at lab L, 19.03 vs 19.06 at production L).
- "Adjust for S23's prep": none needed against v2s23 — the study's S1 arm is v2s23's SWA path (`catalog/attention/
  preattn_prep.py`, `D8/attention.py`, `norm_gate_retiled.py` byte-identical between v2s1 and v2s23), and the lab chain
  with S23 neighbours already used S23's qkv kernel. (The critic's -255.6..-280.7 vs an arm with r5's faster prep is the
  booking against the r5-based P2 floor, not the delta against v2s23.)
- Served corrections [est]: the lab S1 SWA kernels sum to ~29.3 us/layer vs ~27.4 served (README §6): up to +87 us/step
  less gain if the inflation is all in the S1 arm; served `attn_swa` in v2s23 1,220.6 us/step at rank 0 (gates_s23
  RESULTS, B/B). Lab power 0.4-1.2 kW vs ~2.1 kW served (not modelled). Engagement on the gen arm's measured window ~100 %
  of decode steps [derived: pure decode steps in decode graphs]; breakable-prefill replays (context bursts) take the S1
  path.
- So: **class A -0.24..-0.34 ms/step [est]; class B -0.23..-0.33 ms/step [est]**. On the v2s23 B/B pair (23.046 ms,
  hecate0258/0264): **22.71..22.81 ms [est]**. Prefill: none (the fused path never runs on context rows) [derived].

### Deviations (S7a)

S7a-1. The kernel is modified (three changes above), not byte-identical to the booked arm `4029385b...`; bitwise equal to it
on 55/55 accepted cases, same registers, same pre-wait map, same isolated speed.
S7a-2. Critic condition 1 is met by making refusal impossible in the kernel, not by a host check with S1 fallback
(decision above); the exact host replay of the split is the tests' oracle. Condition 2 follows (no refusal, no stale
counter) and is tested (shared-workspace sequence; the study's hazard reproduced in the lab: 24/24 counters left set).
S7a-3. The decision sits in `forward` (outside breakable prefill graphs), not in `_attn_impl` as the study's port plan
proposed; inside a breakable prefill graph the layer always takes the S1 path. Reason: the fused path replaces the prep
and the norm-gate too, and both are captured in a breakable graph's segments; deciding in `forward` keeps the captured
code bucket-pure (DESIGN 2.5 a) and needs no positions inside `_attn_impl` (the port plan's open item). Cost: decode rows
of decode-only ranks during breakable-prefill replays keep the S1 path (numerics boundary above).
S7a-4. `depends_on` = (`preattn_prep`, `attention_norm_gate`) (DESIGN 3.1 #21 names `preattn_prep` only): the S1 path is
the fallback on every call the fast path does not take.
S7a-5. One workspace per device shared by the 46 layers (the study's chain did the same); not per layer.
S7a-6. `MAX_BATCH` 32 (the kernel's table takes 64): the cells and the deployment are <= 32 per rank.

### Not verified / open (S7a)

- Nothing served: boot with 16 paths, decode / prefill A/B against `dep8v2s23_*` on both pair classes, nsys evidence, the
  standard GSM8K pair and the long-context pair (user decision c), the canary. No `dep8v2s7a_*` configs rendered.
- Class B timing of the port (the study's class B was measured by the critic only; the port's speed equals the study's
  on class A in isolation).
- BCG on the real engine (T-BCG with the 62-layer model): the breakable-graph decision is unit-tested (`plan` under
  `enable_breakable_cuda_graph()`), not through the engine's runner.
- The engagement line at shutdown depends on a normal interpreter exit; the periodic line covers runs killed otherwise.
- Merge surface with `s6m` (S2b + S4 + S6a, in progress in `V/tree_s6m`): `D8/attention.py` (S6a changed its module
  docstring only; S7a adds `forward`, the `swa_persist` attributes and a branch at the top of `preprocess_qkv` /
  `_attn_impl`), `layers.py`
  (`CONSTRUCT_INSTALLERS`: S6a adds `global_decode_dielocal` after `global_decode_splitkv`; swa_persist goes after it),
  `dispatch.py` (`FAST_PATHS`, `needed_by` tuples), `modeling.py` (`DEP8_PATHS`, docstring), the dispatch test's pin and
  `smoke_*`. S6a's `kv_slot_colocate` re-orders the global pool's K/V slots; `swa_persist` reads the sliding-window pool
  through its own K and V block-offset rows and checks `kv_offset >= 1` [derived: unaffected; to be re-run after the merge].


## Review of S7a (independent review, 2026-11-05; verdict needs_fix: no code defect found, two NOTES / gate-spec items)

**Context.**
- Reviewer: an independent agent of the campaign (orchestrator stamp 20261104-2350).
- Object: `v2s7a-cand` = `a1cfeee`.
- Everything named below is under `V/review_S7a/`.
- Pre-registered criteria: `CRITERIA.md`, sha256 `5715cf33...`, written 2026-11-05 00:51:47 and made read-only before any
  task was queued. They were written before any builder result file was read (`V/out/s7a/*`, `V/out/longctx_acc/*`, this
  NOTES section). The builder's returned summary was known, because it was in the review's task text.
- Every GPU input is the reviewer's own: seeds 73xx and 74xx, lengths, page tables, fills. The FP64 reference and the
  comparison code are also the reviewer's own.
- Exception: the module-level script builds the real attention module, manager and metadata through the construction
  helpers of the export's `test_modeling_v2_dep8_swa_persist.py`. It calls them with its own seeds and lengths.
- Scripts are in `jobs/` (sha256 in `jobs_sha256.txt`). Results are in `out/`.

### Static

- **S1, export.** `R/tools/tree_check.sh a1cfeee export` (tool md5 `c7f34ead...`): rc 0, "67 package files differ from
  the image's, all committed and intended; 2 of 2 declared engine files changed" (`tree_check_a1cfeee.txt`).
  - `snap` = export + `git archive a1cfeee tests`. Its package and engine files are identical to the builder's tested
    snapshot `out/suites/snap_df4ea1e1ab07` (`diff -rq` empty).
  - The tests differ in one file (`9f07c50`). That diff changes only docstrings and one `print()` string; no assertion or
    call changed (read from the diff).
  - The pre-registered "AST equality" wording is not literally met, because of that print string. Pass with this note.
- **S2, kernel provenance.**
  - `confirm2/swaf.cu` sha256 is `4029385b...`.
  - The device-side diff of the port is exactly the three declared changes:
    1. the piece table: 320 entries in shared memory, filled in place, and the refusal branch removed;
    2. CTA 0's post-wait `atomicAdd` launch counter;
    3. `#ifdef`s around the test kernels.
  - The reorder (the trailing split piece moved right after the leading one) reproduces the study's two-pass order. Only
    the first piece can be split on side 1 and only the last on side 2 (`np == 1` otherwise).
  - The host side is the C ABI.
- **S3, tags and scope.** `v2s23` = `f277be5`; `v2s7a-cand` = `a1cfeee` = tip of `s7a`. No other tag sits on
  `f277be5..a1cfeee`. The stage diff touches the D8 directory (`INTENDED_PATHS`), tests and NOTES only.
- **S4, BCG / graph / host rules (code reading; DESIGN 2.4, 2.5).**
  - (a) `LayerSwaf.plan` checks `is_in_breakable_cuda_graph()` (a ContextVar, set by the BCG runner for capture and
    replay) before it reads anything.
  - (b) Everything else `plan` reads is constant for a pure-decode graph of one batch size: `md` counts and flags, kwargs,
    `position_ids` dtype and shape, the cached KV view. The FP8 KV scale is read eagerly, and a capture before that read
    takes S1. There is no `.item()` or other host sync, and no persistent allocation, inside a capture: `out` is a
    graph-pool tensor. `cudaFuncSetAttribute` runs at install (`prepare`); the launcher's `prepare` call is then a cached
    no-op. G12 E5 confirmed this: a real-manager capture worked.
  - (c) The captured pointers are persistent: workspace and counters (allocated at install), metadata buffers, the KV
    pool and the RoPE table.
  - (d) `_d8_swaf_call` is set and cleared in one `forward` (try/finally) and never reached under BCG.
  - (e) The k_swaf / S1 boundary is documented. The batch variance *within* k_swaf is not (finding 1).
- **S5, piece bound.**
  - Method: the reviewer's own replay of the split, written from `swaf.cu`. It ran over 296,800 batches (random,
    structured families, hill-climb) and produced `static/s5_result.json`.
  - Most pieces on one CTA: **128**, at B 8 with all L = 1 (N = 128 units, G' = 1). That is ≤ 157, the bound at B 32, and
    ≤ 320, the table size. The launcher bound at B 64 is 314.
  - The export's `pieces_per_cta` equals the replay on all 296,800 batches.

### Lab task `rv_s7a_gpu` (task `3_20261105-010550_rvS7a_gpu`, pool lab, holder 967476, hecate0198, class A 1202-TS6; output `out/gpu_3_20261105-010550_rvS7a_gpu.967476/`)

**Op level (GPU 0).**
- Own inputs:
  - pool: 8,192 entries of 32 KiB, with 1.76 % of V values saturated at ±448;
  - every page outside a window points at entries filled with 0x7F;
  - own GPT-J table;
  - eps 1e-6, q_scale 1, sm 0.125.
- The study kernel was built here from `confirm2/swaf.cu` with its own flags. The export's served and test libraries were
  built here too.

Results:
- **G1: bitwise equal to the study's k_swaf on all 11 accepted cases.** The cases are O1-O10 (B 1..32; L 2,048..147,455;
  page-boundary and slot cases) and X1 with L = 1,000. On each case 0 bytes differ, for:
  - the output;
  - the whole pool after the append;
  - the e4m3 Q (`dbg_q8`);
  - the pre-norm attention.

  The served build equals the test build bitwise.
- **G2, FP64.** Pooled 0.320-0.326 %, worst row 0.322-0.340 % (O cases).
- **G3: 11 batches the study refuses.** The study's flag was set on all 11:
  - X1 with L ∈ {1, 2, 33, 100, 512} among 31 long requests;
  - X2: B 32 with L 1..64; B 32 all L = 1; B 16 with L 1..300;
  - X3: mixed windows, B 32, L 1..147,455;
  - X4: the CUDA-graph padding shape (27 long + 5 rows of one dummy request, L 2);
  - X5: S5's arg-max batch, 128 pieces.

  The study left 2-32 rows unwritten and 0-2 counters set. The port wrote every row (pooled 0.278-0.325 %, worst
  ≤ 0.341 %) and left `cnt` all zero. Every row the study did write is bitwise the port's.
- **G4, shared workspace across X1 → O1 → X2 → O2 → X3 → O1.**
  - Port: every O launch is bitwise equal to its fresh-workspace twin, and the counters are 0 after every launch.
  - Study control: 1-2 counters were left set after every launch. Its O launches were still bitwise in this sequence.
- **G5, CUDA graph, B 32.**
  - Capture: counter +0.
  - Then 10 in-place replays: O1 + 1, O2, X1(100), X2, X3, X4, X5 padded with duplicate rows, O1 + 33, all L = 1, O6.
  - Each replay is bitwise equal to eager on output and pool, adds +1 to the counter, leaves `cnt` 0 and has no NaN rows.
- **G6, NaN tails.** Setup: 0x7F and 0xFF; K, V and both. The poisoned positions are slots ≥ L of the last page, slots
  < L-W of the first page, slot L-1 before the launch, and the page before and the page after the window. Cases O1, X1(100)
  and X3: output bitwise equal to the clean run, all finite, appended bytes equal.
- **G7, determinism.** O2 and X3, 5 runs each: bitwise equal (output and pool).
- **G8, delayed PDL producer.** With the wait, equal at 300 µs and at 50 µs. The no-wait control differs at both spins
  (470,401 elements).
- **G9, batch-variance record.**
  - O1 rows 0-7 run as B 8 against the same rows inside B 32: **3,309 / 65,536 elements differ**.
  - X3 rows {0, 7, 17, 28} alone against in batch: **2,017 / 32,768 differ**.
  - The L = 100 row of X1 alone against in batch: 0 differ.

**Module level (GPU 1).**
- Setup: a real sliding-window `MuseSparkOpenAttention` (weights seed 7401, q_scale 5.473), the export's installers and a
  real `KVCacheManagerV2`. The fused and S1 paths each ran on the same pool state.
- **G10:** the appended K/V bytes are bitwise equal on M1-M5, and the fused path engaged once per call.
- **G11, FP64, pooled / worst, fused vs S1:**

| case | fused | S1 |
|---|---|---|
| M1 (B 32, 141.6k) | 0.333 / 0.343 % | 0.811 / 0.944 % |
| M2 (L 100 among long) | 0.334 / 0.341 % | 0.817 / 0.945 % |
| M3 (L 1..64) | 0.331 / 0.343 % | 0.855 / 1.063 % |
| M4 (mixed windows) | 0.333 / 0.344 % | 0.838 / 1.006 % |
| M5 (manager given the 2,048 window, B 16, L 9,018..16,837) | 0.333 / 0.341 % | 0.800 / 0.906 % |

  Fused ≤ S1 on every case, every value finite, `cnt` 0.
- **G12, engagement through `module.forward`:**
  - E1: 20 harness-shaped steps (B 16, L 8,872..17,066, windowed manager) gave 20 device launches, 20 eager calls and no
    S1 reason.
  - E2: a context step gave 0 launches (`context_rows`).
  - E3: inside `enable_breakable_cuda_graph()` the plan is None; outside it, a plan.
  - E4: B 33 takes S1 (`batch_above_32`).
  - E5: a decode graph of `module.forward`: capture +0, 5 replays +5, replays bitwise equal to eager.

**SASS (GPU 2) and task `rv_s7a_sass2` (`3_20261105-010945_rvS7a_sass2`, same holder; output `out/sass2_3_20261105-010945_rvS7a_sass2.967476/`).**
- The reviewer's own build of the served library: 80 registers, 8 B local, 15,360 B static + 207,360 B dynamic = 222,720
  B, under the 232,448 B opt-in; `check_kernel` None.
- The wait opcode is `ACQBULK`, identified on the reviewer's own pair of probe kernels.
- `k_swaf<4>`: 5,592 instructions; waits at 0x4d70 and 0x97d0. 1,599 instructions are reachable before the wait; that
  count includes the `CALL`ed `__cuda_sm20_div_s64`.
- **G13:**
  - 0 global stores, atomics or reductions before the wait.
  - Global loads before the wait:
    - 4 `LDG`: `seq_lens` (line 291);
    - 2 `LDG.E.CONSTANT`: the block table (`__ldg` at line 393);
    - 6 `UBLKCP.S.G`: `bulk_g2s` of `ka` / `va` at lines 406-407, where `ka` / `va` = `P.pool` + entry × 32 KiB + head ×
      2 KiB (lines 394-395);
    - 24 `LDGSTS`: the KV pool (lines 413-414).
- Tool notes (post hoc, recorded):
  - The first run's function-name grep missed the anonymous-namespace mangling, so its map never ran. It was rerun in
    `rv_s7a_sass2` with the grep fixed, `CALL` traversal added, header lines attributed to their call site, and
    `nvdisasm -gi`.
  - That rerun's automatic allowlist flagged the 6 bulk copies only because the call-site text lacks the literal
    `cp.async`. By the source lines above they read the KV pool, which the pre-registered criterion allows. Pass.
- The builder's count "LDG 5 (lines 291/304)" differs from the 4 LDG at line 291 found here (line 304 is a shared store).
  The loads come from the same sources.

**Long-context harness (CPU in the image).**
- **H1.** Two dry runs gave identical manifests (`07b1a6ab...`). The reviewer's own prompt builder reproduces all 1,319
  per-question digests, and another seed gives a different digest. Prompts are 8,840..17,047 tokens (mean 13,058.5), so
  every sliding-window window is full at every decode step.
- **H2.** The tail token ids equal the tokenization of SEPARATOR + `gsm8k_eval.py`'s shots and question on 49 questions
  (pre-registered: 50; the index step gave 49). The prompt format and `max_tokens 256` / `temperature 0.0` /
  `stop ["Question:"]` appear literally in both scripts.
- **H3.** `compare.py`'s McNemar p equals the reviewer's exact rational computation on 6 synthetic configurations with
  shuffled record order (|Δ| = 0, including b = 1, c = 60). It refuses a differing manifest and a missing question.
- **H4.**
  - Harness-shaped steps engage k_swaf (G12 E1).
  - The share of the served long-context run's decode token-steps that k_swaf would serve is estimated at **0.68-0.79
    [est]**. The estimate is from a scheduler model (`static/h4_sim.py`; prompt lengths from H1, answers 40..256 tokens):
    - ADP over 8 ranks, 16 requests per rank, max_num_tokens 8,192 with chunked prefill, BCG at ≤ 3,072 tokens.
    - 0.17-0.29 of the decode token-steps fall on mixed steps and 0.02-0.05 on breakable-prefill replays; both take S1.
  - The gate spec has no minimum for this share (finding 2).

### Lab task `rv_s7a_suites` (task `3_20261105-010550_rvS7a_suites`, pool lab, holder 967493)

Node hecate0144, class A 0200-RC5. The runner is `jobs/s2b/run_suites_task.sh` on `snap`. The baseline is
`out/suites/snap_pristine_caf402abc311_dbab2f63b928`, re-checked first: all 395 files are byte-identical to P.

- **T1 passes.**
  - Baseline: 2,717 tests, 2,695 passed, 21 failed, 1 skipped.
  - Tree: 3,416 tests, 3,386 passed, 20 failed, 10 skipped.
  - **Tree failures the baseline does not also have: 0.** The 20 shared failures are the comm op matrices, gpt_oss
    mxe4m3, and qwen4_exp GDN / qsa. One baseline qsa failure passed in the tree arm.
  - Tests only in the tree: 699 (690 passed, 9 skipped).
  - The swa_persist test cases (junit names containing `swa_persist`) ran: 59 passed, 0 failed, 0 skipped.
  - Smoke `smoke_s7a.py`: 25/25.
- Output: `out/suites_3_20261105-010550_rvS7a_suites.967493/`.

### Findings

1. **Batch variance within k_swaf is not recorded (DESIGN 2.5 e, 6.5). NOTES, must fix.**
   - What: a request's k_swaf output depends on the other requests in its batch. The work split, and therefore which
     (request, KV head) items are split across two CTAs and merged, changes with the batch.
   - Evidence (G9): 3,309 / 65,536 elements differ (O1 rows as B 8 against inside B 32), and 2,017 / 32,768 (X3).
   - Why it needs recording: DESIGN 6.5 asks that a lever that is not bitwise batch-invariant be listed in the stage notes,
     with its element fractions, as accepted rounding-class variance. NOTES lists only the k_swaf / S1 boundary.
   - Context: this is the same class as `global_decode_splitkv`'s batch-keyed splits and is covered by user decision (c),
     but it must be stated.
2. **The served long-context gate measures engagement but does not gate on it (critic condition 3). Gate spec, must fix.**
   - Current spec: `V/jobs/longctx_acc/README.md` and NOTES "Arms, env, provenance" only report device launches / 46
     against decode iterations.
   - Why that is not enough: with no minimum, a run in which k_swaf served few scored steps still passes McNemar.
   - The count is also incomplete:
     - the periodic line is written only from eager forwards, every 60 s, and shows the previous copy;
     - the final line needs a normal interpreter exit, so a tail of graph-only decode can be missing.
   - Fix: before the served gate, pre-register the engagement pass condition, and say how the count is taken after the
     client finishes. A suggested condition: device launches / 46 ≥ 50 % of the rank's decode iterations in the scored
     window, on every rank. The model above estimates 68-79 % [est].
3. **BOS (report).**
   - `tokenizer.json` adds no special token (the harness's lead ids are `[]`).
   - `tokenizer_config.json` says `add_bos_token: true` with class `PreTrainedTokenizerFast`.
   - Not checked: whether the served tokenizer prepends BOS to the standard eval's text prompts. If it does, the
     long-context prompts differ from the standard form by that token.
   - Pairing is unaffected, since both arms send the same ids.
4. **Not re-tested here.**
   - The served gates: boot, A/B, nsys, GSM8K and long-context McNemar.
   - Class B timing.
   - T-BCG on the 62-layer model.
   - The merge with s6m.
   - The o_proj GEMM as k_swaf's PDL dependent. k_swaf triggers its dependents after its last unit, before its merges
     and its `out` stores, so correctness relies on the dense-table o_proj kernels waiting before they read A. The same
     requirement held with the S1 norm-gate predecessor. The study's in-chain check covered the dense neighbours.

**Verdict: needs_fix.** All pre-registered gates pass. No code defect was found. Both must-fix items are NOTES / README
only.

## S7a fixes after review (NOTES and gate spec only; tag `v2s7a-cand2`)

Written 2026-11-05 by the S7a candidate-2 pass of the campaign orchestrator (stamp 20261105-1100). No package or test file
changed, so `v2s7a-cand2` carries `v2s7a-cand`'s package (`a1cfeee`). This pass served nothing and used no GPU.

| review finding | done here |
|---|---|
| 1 batch variance within `k_swaf` not recorded (must fix) | recorded: "Finding 1" below (DESIGN 6.5 batch-variance record) |
| 2 the long-context gate measures engagement but does not gate on it (must fix) | pass line and count procedure pre-registered: "Finding 2" below, before any served S7a run |
| 3 BOS (report) | not addressed; open |
| 4 not re-tested | unchanged; open ("Not verified / open (S7a)") |

### Finding 1: batch-variance record for `k_swaf` (DESIGN 2.5 e, 6.5)

**`k_swaf` is not bitwise batch-invariant.** A request's output row depends on the other requests in its decode step.

Mechanism [derived from `ops/attention/_swa_persist/swaf.cu`: header lines 30-37, kernel lines 324-332]:
* The units are (request, KV head, window page), in b-major order. The batch's unit count N sets G' = min(grid, max(1,
  N / maxpages)) and the contiguous unit range [cta N / G', (cta + 1) N / G') of each CTA.
* A CTA hands its units to its 16 consumer warps round-robin and merges the warps' partials in a fixed order.
* An item that straddles two CTAs is merged across them.
* So the batch decides how an item's pages are grouped per warp and merged, and therefore the order of its floating-point
  sums.

Measured by the review (G9; `V/review_S7a/out/gpu_3_20261105-010550_rvS7a_gpu.967476/op.log` line 78; hecate0198, class A
1202-TS6). The elements are those of the `[rows, 8192]` bf16 output:

| case | compared | differing elements | fraction |
|---|---|---|---|
| O1, rows 0-7 | as a B 8 step vs the same rows inside the B 32 step | 3,309 / 65,536 | 5.05 % |
| X3, rows {0, 7, 17, 28} | as their own step vs inside the X3 step (B 32, mixed windows) | 2,017 / 32,768 | 6.16 % |
| X1, the L = 100 row (row 0) | alone vs inside the X1 step | 0 / 8,192 | 0 % |

The review did not record the size of the differing elements (max abs / ulp) [not measured]. Over its batches of
different composition, every k_swaf row stayed at the same FP64 error level:
* O cases (B 1..32): 0.320-0.326 % pooled, worst row 0.322-0.340 % (G2);
* the 11 batches the study refused (X cases, including the CUDA-graph padding shape X4): 0.278-0.325 % pooled, worst row
  <= 0.341 % (G3);
* module level, against the S1 path's 0.800-0.855 % pooled: 0.331-0.334 % pooled (G11).

**Classification:** accepted as rounding-class variance (DESIGN 6.5). It is the same class as `global_decode_splitkv`'s
batch-keyed splits (S1, `SPLITS_BY_BATCH`).
* It is judged under user decision (c): the error against the exact-math reference at <= 1.05x production, with the
  served GSM8K and long-context GSM8K paired McNemar as the final arbiter (user ruling 2026-11-05 ~05:40 PST).
* It adds to the k_swaf / S1 boundary already recorded ("Numerics boundary (DESIGN 2.5 e)" in "The fast path"). In
  serving, a decode row computed by `k_swaf` depends on the requests co-scheduled on its rank and on the CUDA-graph padding
  rows of the step.
* The served canary sends one request at a time (`stream_canary.py`: serial). So each streamed / unstreamed pair is
  decoded at the same batch composition (B 1 on its rank), and this variance does not enter the canary's comparison
  [derived].

### Finding 2: the long-context gate's engagement pass line, and how the count is taken (pre-registered here, before any served S7a run)

**Pass line.** It must hold on every one of the 8 ranks of `dep8v2s7a_acc`'s long-context run:

  **n_r / N_r >= 0.50**

The terms, for rank r over the bracket defined below:
* **n_r**, the pure decode steps `k_swaf` served: (C_end,r - C_start,r) / 46 - d_r.
  * C is the device launch counter, which counts every launch, CUDA-graph replays included.
  * An engaged decode step is one `k_swaf` launch on each of the 46 sliding-window layers.
* **d_r**, the ADP-dummy-only iterations: iteration-log lines with `adp_dummy_ctx_tokens` > 0 or `adp_dummy_gen_tokens`
  > 0.
  * A dummy decode step can be served by `k_swaf`, but it is not scored work.
  * Every dummy iteration is subtracted whether or not it launched the kernel. That can only lower n_r.
* **N_r**, the decode iterations: lines `[RANK r] iter = ...` of the iteration log (`print_iter_log: true`, as in the
  acc arms) with `num_scheduled_requests` > 0 that are not ADP-dummy-only.
  * Context-only iterations are not separated out. So they count in N_r, although `k_swaf` cannot serve them, which can
    only lower the share.
  * The reason they are not separated: in `V/gates_s6m/runs/dep8v2s6m_acc` the per-iteration `states` dict lags the
    scheduled batch. At rank 0, iterations 1045-1050, `num_scheduled_requests` is 1 while `states` says
    `num_generation_tokens` 5.
  * At concurrency 128 almost every context chunk runs in a mixed iteration with decode rows [derived], so few
    iterations are context-only.

The review's model estimated 0.68-0.79 [est], but in decode *token-steps*. No estimate exists in iterations.

Outcomes:
* A rank below 0.50 fails the engagement condition.
* A rank whose bracket cannot be formed (below) is "not measured".
* In either case the long-context McNemar is reported but cannot accept S7a under user decision (c). The arm may be
  re-run. This line and this procedure are not changed after any S7a run.

Reported per rank: C_start, C_end, (C_end - C_start) mod 46 (expected 0), d_r, N_r, n_r / N_r, and the `s1_path_calls`
reasons of the rank's last line.

**Why the count needs a procedure (facts).**
* The interpreter-exit line `... device_launches={...} ... final=1` comes from an `atexit` hook
  (`Engagement._at_exit`), so it is written only on a normal interpreter exit.
* Each of the 10 `dep8v2s6m_*` served worker logs in `V/gates_s6m/runs` holds the srun step's `CANCELLED ... DUE to
  SIGNAL Terminated` line. None holds a `final=1` line of the die-local engagement counter, the analogous shutdown line.
  So no exit-time line is to be expected in served arms.
* The periodic line is written only from eager forwards outside breakable prefill graphs (`LayerSwaf.plan` ->
  `Engagement.maybe_log`), at most once per 60 s. It reports the count that the previous written line copied
  asynchronously.
* Decode CUDA-graph replays run no host code. So a run's last periodic line misses up to a period of launches plus the
  graph-only decode tail.

**The bracket.** The acc arm's benchmark command adds, around the unchanged harness call `longctx_gsm8k.py`:
* `sleep 65` before it;
* after it exits: `sleep 65`, trigger T1, `sleep 65`, trigger T2, `sleep 65`, trigger T3.

A trigger is 32 concurrent `/v1/completions` requests, not scored:
* each request is >= 4,096 token ids that occur in no earlier prompt, so the prefix cache cannot shorten its context step;
* `max_tokens` is 1.

Why a trigger writes a line [derived]: the image's default `prefill_capture_num_tokens` stops at 3,072 tokens
(`tensorrt_llm/llmapi/llm_args.py:5933-5934` of the image's source, `pristine_src`), and the acc arms set none. So the trigger's context step runs eagerly, outside a breakable
graph. On a rank idle for >= 60 s it writes a line and starts a new copy.

For each rank r:
* **L_a** is r's first engagement line at or after the harness's first request.
  * It must lie within 60 s of that request, and r's previous line must be >= 60 s older. The 65 s idle gap ensures
    both.
  * **C_start,r** is the `device_launches_at_previous_line` value of r's next written line. That is the count copied at
    L_a, before any harness decode step on r.
* **L_b** is r's first engagement line after the harness's last response (at T1, or at T2 if T1 sent r nothing).
  * **C_end,r** is the value of r's next written line (at T2 or T3). That is the count copied at L_b, after every harness
    decode step.
* **The bracket** is r's iteration-log lines with timestamps in [t(L_a), t(L_b)], in seconds, both ends inclusive.
  Inclusive ends can only add iterations to N_r and dummies to d_r.
* A rank with no L_a, no L_b, or no written line after L_b by T3 is "not measured".

The tool that applies this does not exist yet: the line and iteration-log parser, and the trigger client. It belongs to
the S7a gates step and must implement exactly this. `V/jobs/longctx_acc/README.md` ("Gate use") still says "report";
this item supersedes it for the gate.
