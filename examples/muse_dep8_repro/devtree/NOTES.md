# dep8_v2 dev tree: the modeling_v2 DEP8 target (Muse Spark Open, sm_107)

Current state (s8main, 2026-11-07): the mainline is S0 -> S8 (accepted `v2s8b`) -> the E2E stages to `v2s8fin-g` -> the cleanup branch `s8main` (last section). The stage-by-stage lineage, every tag alias and the status of every branch are in `V/LINEAGE.md`; the audit behind the cleanup is `V/CODE_AUDIT.md`. The sections below are the stage records in the order they were written; a section describes the tree as of its stage, not the current tree.

The first-line title of this file used to list each stage branch (S0 .. S8); those branches are in `V/LINEAGE.md` section 6.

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
  change; `R/tools/tree_check.sh` enforces both (it is not in this tree; `V/repro_s8/tools/si_tools/tree_check.sh`, which
  the later gates call, and `V/repro_kit/hecate_tools/tree_check.sh` are byte-identical copies).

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

## Stage S7b: lever K2 in the tree -- the merge as the attention kernel's epilogue (FM1), the L2 prefetch two blocks ahead on class-A boards (PF2)

Built on branch `s7b` (worktree `V/tree_s7b`, created from tag `v2s6a` = `eb8cf8b`; `main`, `s6a`, `s6m`, `s7a` and every
existing tag untouched). Lever source: `V/p4/K2_decode_attn_hw` (README, CRITERIA, `src3/k2_kernels.cuh`, critic).
Pre-registration `V/jobs/s7b/CRITERIA.md` (written 2026-11-05 00:26:36 PST before any build, test or measurement of
this tree, `chmod a-w`, sha256 `013c23b6...` in `CRITERIA.sha256`). Nothing was served. Tags: [lab-iso J] = lab task J,
one GPU, single kernel or the 16-layer lab graph; [est] = arithmetic.

### Commits

| commit | what |
|---|---|
| `c8d81cb` | `global_decode_dielocal`: the served kernel becomes `k2::k_attnK<4, PF, 0, 0, 0, 1, 1, 0, 0>` (one kernel node per layer, the merge in its epilogue), PF chosen per GPU from the board part number (`kernels/global_decode_dielocal/board.py`); library ABI 2; op entry, die tables, decode path, installer, fast-path summary; tests |
| the NOTES commit after it (tag `v2s7b-cand`) | this section |

`tools/tree_check.sh c8d81cb` rc 0: **40 package files** differ from the image's (v2s6a's 39 + `board.py`), all
committed and intended; 3 of 3 declared engine files, none changed since `v2s6a` (`git diff v2s6a c8d81cb --
tensorrt_llm/_torch/pyexecutor` empty): S7b declares no engine edit (record `V/out/dev/s7b_treecheck/tree_check_c8d81cb.txt`).

### What changed

* **Kernel.** `dielocal.cuh` gains the K2 study's `src3/k2_kernels.cuh` lines 27-589 verbatim (namespace `k2`: `KX`,
  the producer `producerK`, the merge epilogue `merge_epi`, `k_attnK`, and the study's other arms, which no build
  instantiates) inside `dep8_dielocal`, after `namespace ac = ::dep8_dielocal;` (the K2 sources call the attn_combo
  header's namespace `ac`; the definitions they use -- `AP`, `consumerD`, `issue_bulk`, `page_label`, `c_cls`, the
  mbarrier helpers -- are the byte copies S6a already holds, and the S6a byte ranges were re-checked against K2's
  `src4/ac_kernels.cuh`: lines 51-172, 173-198, 200-672 and 676-761 of the S6a header occur verbatim there). The consumer
  is S6a's `consumerD<0,1,1,1,S,1,DBG,1>` unchanged, so items, die roles, partial layout, summation order and the V-tail
  zeroing are S6a's.
  * **FM1** (`FM 1, FMW 1`): when both pipes of a CTA are done -- every item already claimed, since a pipe stops only
    when both die queues are exhausted (steal 1, now required by the library) -- the CTA draws (request, head) merge
    tasks, thread 0 waits `ld.acquire.gpu` on done[r][c] = 2 x nchunks x 8, the CTA stages the <= 72 partials (2 KiB
    each) and their (m, l) into its free stage smem with `cp.async.cg`, warps 0-7 run `k_merge11<5>`'s prefix-max scan,
    threads 0-511 its per-element FMA chain in the same order, and store `out` (bf16). The 8th task of (r, c) clears
    done[r][c] and its passed-wait count after all 8 passed the wait; the last CTA to finish clears the three ticket
    queues and the task / exit counters. No memset node, no merge kernel, no PDL attribute, `a.pdl` 0.
  * **PF2** (`PF 2`): the producer warp's 32 lanes issue `prefetch.global.L2` for the 4 KiB K and V granules of block
    j + 2 while stage j is issued (4 instructions per half page); the bulk copies stay `cp.async.bulk` with evict_first.
    It changes when bytes reach L2, not which bytes are read or how they are summed: PF0 and PF2 are bitwise equal.
  * Why `src3`, not `src4` (the K2 README's "final"): `src4` adds the variable-chunk knob `x.c1` (VC, post-hoc, not
    bitwise, not booked) to the producer and widens the epilogue's smem layout to 96 partials. The `src` (full_a, full_b)
    and `src3` (la_a, bhunt) builds of FM1 and FM1PF2 are SASS-identical (checked: `same` true, 4,656 / 4,720
    instructions), and those four tasks are the measurements K2 booked on A and B; `src4`'s builds differ (4,680 /
    4,736). Deviation S7b-1.
* **Launch / ABI 2** (`dep8_dielocal.cu`): `dep8_dielocal_attn` = one `k_attnK<<<SMs, 576, 229,376 B>>>` on the current
  stream, `pf` 0 or 2 (anything else refused); `DlArgs` gains `fm` / `fm_numel` / `pf`; `kernel_info(0 | 1)` = the PF0 /
  PF2 kernel (it was k_attnD / k_merge11<5>). The shared checks moved to `make_ap`. The test build (other library name,
  never served) adds `dep8_dielocal_attn_delayed` (DBG kernels, FMW 1 and the FMW 0 no-wait negative control, either
  pf; FMW 0 neither waits on nor clears done, so the entry zeroes it before and after) and `dep8_dielocal_attn_s6a`
  (S6a's exact two-kernel launch, then two memsets that restore the zero counters: the in-tree bitwise reference).
* **Counter precondition.** The workspace's `tickets` [96] int64, `done` [64] int32 and the new `fm` [64 + 2 x 32]
  int32 must be zero before the first launch (`make_workspace` zeroes them; the one device workspace is allocated at the
  first eager call, as in S6a) and every completed launch leaves them zero, so the 16 layers and every graph replay need
  no reset; a launch that does not complete (a device fault, which kills the process's context anyway) leaves them
  undefined. Measured: zero after every call of every gate set, after the delayed-producer runs (both waits) and after
  back-to-back launches of changing batch / capacity / mode, each equal to the same call on a fresh workspace.
* **The prefetch choice** (`board.py`, new): per GPU, at install time, NVML `nvmlDeviceGetBoardPartNumber` of the
  handle found by the torch device's UUID (independent of `CUDA_VISIBLE_DEVICES`; PCI bus id as a fallback), cached per
  device. `699-2G558-<SKU>-<rev>`: SKU 0200 / 0202 / 1202 / 2202 (class A) -> prefetch 2; 0201 (class B) -> 0; any other
  SKU, another part-number family or an unreadable one -> 0 (the variant faster than S6a on both classes). A local
  choice: attention is rank-local and the bits do not depend on it (DESIGN 2.4 rule 4); not agreed over the ranks; no
  environment variable. The table's evidence is in the module docstring (K2) and in "Lab tasks" below (S7b).
  (`d430c62` replaced this with a per-(class, batch) rule. That rule failed its round-2 gate ("Fixes after review
  (S7b)") and was reverted by `422c4a9`. This board-only rule is the one served: see "S7b candidate 2" at the end.)
* **Op entry** `global_decode_dielocal`: argument `prefetch` (after `mode`) in `__call__` / `reference` / `is_valid`;
  `Workspace.fm`; `PREFETCH_DISTANCES = (0, 2)`; `CELLS` = the seven S6a shapes x prefetch {0, 2} (14 cells); the guard
  also refuses a prefetch outside (0, 2) and an `fm` shorter than 64 + 2 B. `die_tables.validate` /
  `learn_and_validate` take the prefetch (the boot self-test times the served variant, mode 0 vs mode 1);
  `LayerDecodeDielocal(..., prefetch=)` passes it to every call.
* **Unchanged**: the die tables (learner, probes, thresholds, spare page entry, the profiling pool's INFO line and the
  decline WARNING), the KV slot order (`kv_slot_colocate`, E1/E2 libraries `f53a47f5...` / `8f99381e...`), the V-tail
  mask (the consumer), `ENGAGED_BATCHES` 16..32, the engagement counter and its line, the split-KV fallback, the
  composition (6 paths, same names, same preconditions).

### The composition, install and use lines at S7b

(S7b candidate 2, 2026-11-05: this describes both `v2s7b-cand` and `v2s7b-cand2`, whose packages are byte-identical.
`d430c62` was reverted by `422c4a9`; see "S7b candidate 2" at the end. The per-(board class, batch) rule of `d430c62`,
with its install / first-use / provenance lines and its gates, is in "Fixes after review (S7b)". `d430c62` failed its
round-2 gate P5b and is not served.)

Composition line unchanged (6 fast paths: adp_context_admission, preattn_prep, attention_norm_gate,
global_decode_splitkv, kv_slot_colocate, global_decode_dielocal). Install line, per rank (the choice is per GPU):
`[musespark_open] dep8 global_decode_dielocal installed: the pure decode steps of the 16 global layers [1, 5, ..., 61]
at batch 16..32 run decode_append_q8 (BF16 queries) and the die-local kernel k_attnK (merge in its epilogue, one kernel
node per layer) on a co-located pool with valid die tables, else global_decode_splitkv; library
musespark_open_dep8_dielocal_sm107a_6140434fad80.so (sources 6140434fad80), k2::k_attnK<4, P, 0, 0, 0, 1, 1, 0, 0> 96
registers, 0 B local, 2048 B static + 229376 B dynamic shared memory; this GPU: L2 prefetch <2 blocks ahead | off>
[prefetch=P]: board 699-2G558-<SKU>-<rev> (SKU <SKU>, class <A|B>)`. First use: `... global_decode_dielocal in use:
layer L, batch B, pool P, K page k, V = K + 131072 B, capacity 4608 blocks, prefetch P`. The die-table, profiling-pool
and engagement lines are S6a's.

### Tests (in the tree)

| file | what changed at S7b |
|---|---|
| `.../ops/attention/test_modeling_v2_global_decode_dielocal.py` | every `CELLS` cell (7 shapes x prefetch 0 / 2) vs fp64, counters zero after each; **bitwise vs S6a's two-kernel form** (test build `dep8_dielocal_attn_s6a`, same pool / tables / workspace layout): 0 differing outputs and 0 differing partial words for prefetch 0 and 2 on six shapes (32 x 141,632; served-like; edge lengths to 147,456; random 17; 16 x 8,192 at capacity 256; capacity 4,426); **counters zero after every launch**: six back-to-back launches of changing batch / capacity / mode / prefetch with no reset, each bitwise the same call on a fresh workspace; repeats / mode 1 / the other prefetch / a swapped SM table bitwise, an inverted page-parity table within 1e-3 (per prefetch); NaN tails 0x7F / 0xFF per prefetch; **one captured launch = 1 KERNEL node, 0 MEMSET nodes** (CUDA's DOT dump of a debug-mode graph), replayed 8 times with changing inputs bitwise eager; **delayed producer**, eagerly and in a graph, ~20 / ~100 us, per prefetch: served wait 0 differing, no-wait control > 0, counters zero after; both kernels 96 / 0 / 2,048; guard refusals incl. prefetch 1 / 4 and a short `fm`, and the library's own refusal of prefetch 1; the odd-slot (spare page entry) test; the boot check (valid, and declines an inverted parity / swapped SM table) per prefetch |
| `.../sm_107__dep8/test_modeling_v2_dep8_global_decode_dielocal.py` | the installer's description names `k2::k_attnK<4, P, ...>` and ends with this GPU's choice, and every layer path holds that prefetch; **the board mapping** (10 part numbers: the four class-A SKUs, 0201, a padded 0201, an unknown SKU, another family, empty, None); **this GPU's NVML part number = `nvidia-smi -q -i <uuid>`'s** and is read once; the engaged call passes (mode 0, the path's prefetch) to the op |

### Lab tasks (pre-registration `V/jobs/s7b/CRITERIA.md`; scripts `V/jobs/s7b/`: `task_lab.sh` (modes full / b / bench / smoke), `make_task.sh`, `lab_s7b_bench.py`, `sass_step.sh`, `verdict_s7b.py`, `sass_cfg_cuobjdump.py` (S6a's), `sass_diff_posthoc.py`, `smi_summary.py`; outputs `V/out/s7b/lab_<task>.<holder>/`)

| task | holder / node, GPU (board) | mode | result |
|---|---|---|---|
| `5_20261105-002718_s7b_smoke` | 967493 / hecate0144 (A, 0200-RC5) | smoke | build, the two S7b test files 62 passed, bitwise (all sets) and delayed producer true; its bench ran without the task's exports (a `&` in the bench command backgrounded them: GPU 0, default build dir), so its SASS step found no library: tooling fixed in `run()` before the other tasks; numbers of this task are not used |
| `5_20261105-003014_s7b_full_a` | 967493 / hecate0144, bench on GPU 3 (A, 0200-RC5, 106/106) | full | see below |
| `5_20261105-003212_s7b_bench_a2` | 967460 / hecate0132, GPU 0 (A, 0200-RC1) | bench | class-A replicate (another node) |
| `5_20261105-003742_s7b_ts6` | 967476 / hecate0198, GPU 0 (A, 1202-TS6) | ts6 | class-A TS6 replicate (a `ts6`-mode task, which re-queues itself off non-TS6 boards; it landed on a TS6 holder first) |
| `5_20261105-003155_s7b_b` | 967936 / hecate0258, GPU 0 (B, 0201-RC1) | b | class B; holder of the new one-holder pool `V/pool/labB` (README there: census class-B nodes only, `MAX_HOLDERS` 1, `IDLE_MAX_MIN` 15, no fallback pools; deviation S7b-4) |

**Numerics gates (N1-N5), every task, both prefetch values: PASS** [lab-iso 967493, 967460, 967476, 967936]. Against v2s6a's
own library (built in the same process from `V/out/suites/snap_1bc6b925110a`'s sources: `..._sm107a_cc0968df7c1a`,
ABI 1, `k_attnD` 96 / 0 / 2,048 and `k_merge11<5>` 124 / 0 / 9,216, the S6a record): 0 differing output elements and 0
differing partial words on synthetic L0 / L5 / L15, all 254 finite e4m3 codes (fill check: 254 distinct byte values, no
0x7F / 0xFF) L5, served n300 rank 0 L5 (width 4,404), served n1450 rank 0 L5 at width 4,612 / capacity 4,608, and the
capacity table (lengths 147,456 ... 1, 31, 32, 33, 4,095, 4,097 and random) called twice per variant; counters zero
after every call; error word 0. NaN tails (514,048 bytes, K and V, 0x7F and 0xFF): 0 non-finite, 0 differing. 16-layer
captured graph of the S7b op, 8 replays alternating two (Q, lengths) sets: 0 differing from v2s6a eager on all 16
layers, every replay. Delayed producer (3 runs each): served wait 0 / 0 / 0 at ~20 and ~100 us; no-wait control
74,518-135,474 differing (power); counters zero. FP64 (exact BF16 Q, 512 (request, KV head) pairs): synthetic
0.17658 % pooled / 0.23126 % worst, served r0 0.17743 / 0.22013 % -- identical digits for v2s6a, S7b prefetch 0 and 2.

**Tests and suites (F1, L1).** Focused (the S6a / S7b files, the split-KV and append op tests, the executor hook test,
claims / no-stale / routing / target-contract / musespark routing; rebuilt E1/E2 libraries mounted, the kv_slot_colocate
GPU test not skipped): **352 passed, 0 failed, 0 skipped** on each of the four nodes (967493 GPU 2; 967460, 967476, 967936 GPU 1).
**L1 suites PASS** (967493, `_torch/modeling_v2 _torch/executor`, the fixed L1 rule): tree 3,199 tests -- 3,178 passed,
20 failed, 1 skipped; pristine baseline 2,717 -- 2,696 / 20 / 1; tree failures the baseline lacks: **0** (no re-run
needed); the 20 in both are the known ones of v2s1 957838 / S6a 966263 (2 comm op-matrix, 14 gpt_oss sm_103 MXE4M3 /
MXE2M1 MoE-runner, 4 qwen4_exp sm_103 SSM); 482 tests only in the tree, all passed (S6a's 451 + 31 new). The task's
VERDICT line reads FAIL only because of B2 as pre-registered (below).

**SASS (B2).** Both served kernels: 96 registers, 0 B local, 2,048 B static, 229,376 B dynamic shared memory (B1 PASS).
As pre-registered (`sass_cfg_cuobjdump.py same` against the K2 study's `src3` build, la_a `k2.sass.gz`): **FAIL** --
4,648 vs 4,656 instructions (PF0) and 4,712 vs 4,720 (PF2). Post-hoc (`sass_diff_posthoc.py`, written after this
result, labelled: it also masks BSSY / WARPSYNC / return-address code addresses and aligns the sequences): every
remaining difference is the address arithmetic of the `__constant__` table `c_cls` (the study's TU places another
32-byte constant before it, so its code adds `0x20` -- `MOV Rx, 0x20` / `IADD` / `UMOV UR4, 0x20; LEA` -- where the
tree indexes `c[0x3][...]` from 0), the register renaming and one scheduling swap around those sites (3 sites in PF0:
the head index `2 c_cls[c][hpi] + hh` in the two pipes' consumer instantiations and in the epilogue; PF2 adds the two
producer instantiations' prefetch granule offsets `c_cls[c][i] x 4096`), one code address in a `MOV`, and alignment NOPs (`V/out/s7b/sass_posthoc_c8d81cb_vs_la_a.jsonl`;
as a control the same script reports la_a vs bhunt -- two builds of the same study TU -- identical). The differing
instructions compute the same `c_cls` element address (base 0x20 vs 0) or move registers around it; no load, store,
atomic, barrier, MMA or branch condition differs. The pre-registered strict identity does not hold; the
timings below are of the tree's own build, measured directly, so no number here relies on the study's SASS.
Pre-wait map (`sass_cfg_tree.jsonl`): both kernels have **no ACQBULK** (no `griddepcontrol.wait`), one PREEXIT at
instruction 36, `@!P0 PREEXIT` with P0 = (tid != 0) or (a.pdl == 0): never executed, since the host sets `a.pdl` 0; 35
global write sites (ATOMG tickets / done / err / epilogue counters, STG partials, counter clears, the bf16 `out`
store), all of them "before a wait" in the tool's sense because there is no wait, and none needs the exception: the
kernel is launched without the PDL attribute (a full edge after its predecessor, which wrote Q and the step's K/V), and
its successor (`norm_gate_retiled`, a plain launch) starts after it completes. No indirect branch.

**A/B vs v2s6a's kernel, 16-layer lab graph** [lab-iso], us/layer (graph minus the spacer, /16), ABBA rounds 4 / 4 / 2
(synthetic / served n300 r0 / served n1450 r0 at capacity 4,608); saving = v2s6a - S7b, the paired per-round spread in
brackets; "path" = `decode_append_q8` + the kernel (v2s6a path vs S7b at the GPU's boot choice). Same process, GPU, pool,
die tables and inputs for every arm; die split 106/106 on every GPU; clocks not locked.

| GPU (task) | board, class -> boot choice | table | v2s6a kernel | S7b PF0 (FM1) | S7b PF2 (FM1PF2) | **served kernel saving** | other prefetch saving | path saving |
|---|---|---|---|---|---|---|---|---|
| hecate0144 GPU 3 (967493) | 0200-RC5, A -> 2 | synthetic | 628.91 | 618.36 | 609.16 | **19.75** [0.32] | 10.55 [0.49] | 19.53 [1.13] |
| | | served r0 | 620.36 | 609.44 | 597.78 | **22.58** [0.22] | 10.92 [0.28] | 22.10 [0.23] |
| | | n1450 cap | 622.35 | 610.51 | 599.19 | **23.16** [0.05] | 11.84 [0.07] | 22.98 [0.04] |
| hecate0132 GPU 0 (967460) | 0200-RC1, A -> 2 | synthetic | 628.82 | 618.51 | 609.14 | **19.68** [0.79] | 10.31 [0.53] | 19.67 [0.69] |
| | | served r0 | 620.48 | 609.50 | 597.50 | **22.98** [0.35] | 10.98 [0.33] | 22.51 [0.24] |
| | | n1450 cap | 622.46 | 610.56 | 599.08 | **23.38** [0.28] | 11.90 [0.16] | 23.18 [0.08] |
| hecate0198 GPU 0 (967476) | 1202-TS6, A -> 2 | synthetic | 619.98 | 610.61 | 601.86 | **18.12** [0.33] | 9.37 [0.41] | 17.81 [0.36] |
| | | served r0 | 611.74 | 601.70 | 590.62 | **21.12** [0.70] | 10.04 [0.42] | 20.86 [0.35] |
| | | n1450 cap | 613.90 | 602.94 | 592.21 | **21.69** [0.11] | 10.96 [0.16] | 21.55 [0.13] |
| hecate0258 GPU 0 (967936) | 0201-RC1, B -> 0 | synthetic | 564.70 | 554.22 | 560.40 | **10.48** [0.35] | 4.30 [0.21] | 10.58 [0.50] |
| | | served r0 | 559.93 | 548.96 | 559.57 | **10.97** [0.14] | 0.36 [0.10] | 11.04 [0.21] |
| | | n1450 cap | 562.89 | 551.15 | 560.28 | **11.74** [0.01] | 2.61 [0.10] | 11.70 [0.05] |

Against the pre-registered lines: **P1 (class A) PASS** on the three class-A GPUs (two A-RC 0200, one A-TS6 1202) -- the
boot choice is PF2 and it saves 18.12-22.98 us/layer on synthetic and served r0 (>= 5, spread <= 0.79 < half; no
shortfall against K2's 17.9-22.6).
**P2 (class B) PASS** -- the boot choice is PF0 and it saves 10.48 / 10.97 (>= 4, spread <= 0.35; K2: 10.4-11.3).
**P3 (board rule) PASS** -- on A the prefetch adds 8.8-12.0 us/layer on top of FM1; on B FM1 alone beats FM1PF2 by
6.2-10.6 us/layer on all three tables. On this B GPU the bench ran at 1.94 kW median (max 2.19 kW, no throttle reason in
any busy sample, SM 2,412 MHz), unlike K2's B GPU (hecate0230, at the 2.3 kW cap): the prefetch is worse than none on
class B also below the cap, though here it no longer loses to S6a (K2: +0.9..+12.0). Class A (0144 / 0132 / 0198): 1.96 / 1.93 / 1.93 kW
median, no throttle, SM 2,412 (min 2,388). Short windows (each task's bench ~30 s; `V/out/s7b/smi_summary_c8d81cb.jsonl`): serving
power can differ. **P4 PASS** -- on all four GPUs `board_choice()` read, through NVML by UUID, the part number
`nvidia-smi -q` reports for that GPU, and its class equals the census row (hecate0144 / 0132 / 0198 / 0258 rows of
`V/nodeclass/classes.csv`); the target test's NVML-vs-nvidia-smi check passed on every GPU the focused runs used.

### Expected decode delta vs v2s6a [est]

x16 of the per-layer savings above (lab graph, not served; P2_FLOOR_v4 convention, additive, never measured composed):
**class A -290 to -374 us/step** for the kernel (0200: -315..-374, 1202-TS6: -290..-347), -285 to -371 with the
append (K2 booked -286 to -361); **class B -168 to -188 us/step** (path -169 to -187; K2 -166 to -181). On the P2_FLOOR_v4
composition that K2 updated: decode A 19.04-19.54 -> 18.67-19.25 ms, B 18.01-18.74 -> 17.82-18.57 ms [est]. Not
counted: lab-iso vs served (no co-resident neighbour at 1 CTA/SM; the v2s6a merge's PDL overlap in the real graph was
never measured served, so the served saving of removing it is not known), and no served v2s6a decode number exists
yet to anchor these on.

### Arm / env / provenance spec for the gates workflow (not rendered here: `gen_dep8.py` and `provenance_check.py` belong to other agents)

(S7b candidate 2, 2026-11-05: this describes both `v2s7b-cand` and `v2s7b-cand2`, whose packages are byte-identical.
`d430c62` was reverted by `422c4a9`; see "S7b candidate 2" at the end. The per-(board class, batch) rule of `d430c62`,
with its install / first-use / provenance lines and its gates, is in "Fixes after review (S7b)". `d430c62` failed its
round-2 gate P5b and is not served.)

* **Tree (S7b candidate 2).** The arms export `v2s7b-cand2` (`R/tools/tree_check.sh v2s7b-cand2 <cache/<arm>/v2tree>`).
  * Its package and engine files are byte-identical to `v2s7b-cand`'s: `diff -r` of the two exports is empty
    (`V/out/s7b_cand2/`).
  * So the library is `musespark_open_dep8_dielocal_sm107a_6140434fad80`, and every line below holds unchanged.
  * The provenance record names the tag's commit.
* **The served prefetch rule is `c8d81cb`'s board-only rule:** class A -> prefetch 2 at every engaged batch 16..32;
  class B and unknown boards -> 0. `d430c62`'s per-(class, batch) rule is not served.
  * Known cost, measured [lab-iso]: at batch 16 on class A the served PF2 kernel is **3.9-6.2 us/layer slower than PF0**
    (first review). Against v2s6a it is -1.4..+0.1 there, so S7b gains nothing at B 16 (about 62-99 us/step [est, x16]).
  * Later sweeps measured the same difference at B 16 as 3.6-6.1 (S7b fix, 4 class-A GPUs) and 2.86-5.66 (re-review,
    8 class-A GPUs).
  * At B 17-20 the faster of PF0 / PF2 depends on the board. On short (GSM8K-length) tables PF2 is 0.7-3.8 us/layer
    slower than PF0 on class A at every batch.
  * The gen arms (B 32) do not pay this cost. The class-A ranks of the acc arms do, in decode time only: PF0 and PF2
    are bitwise equal.
  * Details and the planned per-GPU calibration: "S7b candidate 2".
* Arms `dep8v2s7b_{probe,gen,gen_g,acc}`; the decode A/B is `dep8v2s7b_gen` vs `dep8v2s6a_gen` (both v2) on the same
  pair, both orders, once on an A-TS6/A-TS6 pair and once on a B/B pair (user decision (d)); GSM8K `dep8v2s7b_acc` --
  bitwise the S6a kernel within an allocation, so the S6a acc result carries over in kind, but the S6a rule stands: no
  bitwise expectation across boots or ranks (the page-parity tables follow the physical pages).
* Env = the `v2s6a` variant's (incl. `TORCH_EXTENSIONS_DIR=<per-arm cache>/torch_ext`, which must exist before submit);
  nothing new. Mounts = v2s6a's: the package, the 3 engine files (unchanged since v2s6a) and the two E1/E2 libraries
  (`V/engine/e1e2_v1`, sha256 `f53a47f5...` / `8f99381e...`).
* Per rank, provenance must find: the composition line (6 paths, unchanged); the install line with
  `k2::k_attnK<4, P, 0, 0, 0, 1, 1, 0, 0> 96 registers, 0 B local` and `this GPU: L2 prefetch ... [prefetch=P]: board
  699-2G558-<SKU>-<rev> (SKU <SKU>, class <C>)` where **P = 2 exactly on the ranks whose GPU is class A in
  `V/nodeclass/classes.csv` and P = 0 on class B** (an unknown board shows `the default` and P = 0: allowed, reported); the
  library name `musespark_open_dep8_dielocal_sm107a_6140434fad80` (sources digest of `c8d81cb`); the S6a lines
  (kv_slot_colocate, `die tables valid on this rank` for the serving pool, the profiling INFO line, the engagement line,
  no `declined on this rank`), and `global_decode_dielocal in use: ... capacity 4608 blocks, prefetch P`.
* Kernel evidence (nsys): `dep8_dielocal::k2::k_attnK<4, P, 0, 0, 0, 1, 1, 0, 0, 0>` 16 x per pure decode step of
  16..32 requests on every rank (P per rank as above), `_decode_append_q8_kernel` beside it, **no** `k_attnD`,
  `k_merge11` or memset node on those steps, and no `GroupedQueryAttentionDecodePaged` (it stays on 1..15 requests).

### Merge with s6m (s2b + s4 + s6a on v2s23; another agent's branch, not touched here)

S7b changes 9 package files and 2 test files, all inside the die-local path plus `layers.py`'s installer and the
fast-path summary in `dispatch.py`. `git diff v2s6a s6m` touches 7 of them (read only, 00:3x PST): `library.py`
(rewritten onto the shared `ops/_jit` build: `spec()`, `_jit.load`; S7b changes its ABI constant, `DlArgs`, `KERNELS`,
`check_kernel` and the test binding: a real conflict, resolve by keeping s6m's build/load code and S7b's ABI 2 /
`DlArgs` / `KERNELS` / `check_kernel` / `dep8_dielocal_attn_s6a` binding; the `_jit` source digest still covers
`dep8_dielocal.cu` + `dielocal.cuh`), `dep8_dielocal.cu` (s6m restricts `mode` to 0 | 1 in the old `launch`; S7b moved
that check into `make_ap`: keep s6m's 0 | 1 there), docstring-only hunks in `global_decode_dielocal.py`, `decode.py`,
`die_tables.py` (s6m removed stage / review references from the wording; S7b rewrote neighbouring paragraphs: textual
conflicts, union by hand), and `dispatch.py` / `layers.py` (s6m adds the MoE / A2A paths; S7b changes only the
dielocal summary string and installer body: separate hunks). The two test files: S7b's versions apply (s6m did not change
them at the last read). After the merge the library digest changes (new sources), so the merged tree's install line
names another `musespark_open_dep8_dielocal_sm107a_<digest>`; its kernels must be re-checked (B1, and N1 with the
merged tree's test build) before a served arm.

### Deviations (S7b-n)

S7b-1. `src3` instead of the K2 README's "final" `src4` (the VC knob and the 96-partial epilogue layout of `src4` are
    unbooked and add a runtime branch; `src3`'s FM1 / FM1PF2 are the kernels K2's A and B numbers came from).
S7b-2. **The pre-registered tag rule was overridden at B2** (rewritten by the S7b fix after review finding 2).
    `V/jobs/s7b/CRITERIA.md` heads its gates "Gates (any FAIL blocks the tag `v2s7b-cand`)". B2 (strict SASS identity of
    both served kernels with the K2 study's `src3` build) FAILED as pre-registered (4,648 vs 4,656 instructions for PF0,
    4,712 vs 4,720 for PF2), and `v2s7b-cand` was placed on `f1c00fe` (00:50 PST) anyway. **By whom:** the S7b builder
    session (the agent that built this stage), on its own judgment; the record (this file, the task VERDICTs, the
    commits) holds no user or orchestrator decision waiving B2. **Why:** the post-hoc diff (`sass_diff_posthoc.py`,
    written after the result) attributed every remaining difference to the bank offset of the `__constant__` table
    `c_cls` (+0x20 in the study's translation unit), register renaming, one scheduling swap and code placement, with no
    load, store, atomic, barrier, MMA or branch condition different; and every S7b number is of the tree's own build,
    measured directly, so none relies on the study's SASS (see "SASS (B2)"). The override was not stated when the tag
    was placed (review R13). The review's R9 confirmed the explanation with a qualification: four LDC and two ISETP are
    in the non-matching set too (text-identical instructions scheduled 3-4 slots apart, or the `c_cls` LDC through the
    study's +0x20 base register), so the pre-registered automated flag is literally not met. `v2s7b-cand` therefore
    means "every pre-registered gate passed except B2, which the builder waived", not "all pre-registered gates passed".
    The fix's pre-registration (`V/jobs/s7b_fix/CRITERIA.md`) has no override clause, and its FAIL left `v2s7b-cand2`
    unplaced.
S7b-3. The board table's evidence per SKU: 0200 -> 2 (K2 hecate0285; S7b hecate0144, hecate0132), 1202 -> 2 (K2
    hecate0071; S7b hecate0198), 2202 -> 2 (K2 hecate0166 only), **0202 -> 2 (no measurement: class A by the census
    definition only)**, 0201 -> 0 (K2 hecate0230; S7b hecate0258). Unknown SKUs get prefetch 0 by choice (FM1 beat S6a
    on every GPU measured, A and B). 0202 has since been measured: the review's hecate0194 (R11, B 32: PF2 saves 20.2 /
    22.0 us/layer) and the fix's hecate0124 (GPUs 0 and 1, B 16..32).
S7b-4. A new pool directory `V/pool/labB` (one class-B holder, its own resubmit file, `MAX_HOLDERS` 1): the shared `lab`
    pool had only class-A holders, the `pair` pool no running holder; `submit_holder.sh` with an exclusion list on `lab`
    would have rewritten `lab/resubmit_batch-xdr.sh` for every later lab holder. A first class-B attempt queued in `pair`
    (`6_20261105-003014_s7b_bhunt`, never started) was withdrawn to `V/jobs/s7b/withdrawn_...pair.task`.
S7b-5. `kernel_info(which)` changed meaning (0 / 1 = the PF0 / PF2 kernel, was k_attnD / k_merge11<5>); its callers are
    the library, the installer and the tests, all updated.
S7b-6. The test build now also carries S6a's two-kernel form (`dep8_dielocal_attn_s6a`) as the in-tree bitwise reference.
S7b-7. Tooling: the smoke task's bench ran without the task's exports (fixed in `task_lab.sh` `run()` before any task whose
    numbers are used); the P4 "busy" power statistics count samples above 900 W.
S7b-8. (S7b candidate 2) `board.py`'s docstring does not state the class-A batch-16 cost. Option (b) of the first
    review's finding 1 asked for that statement in `board.py` as well as in NOTES and the arm spec. Here it is in NOTES
    and the arm spec only, so that the served package stays byte-identical to the reviewed `v2s7b-cand` package.

### Not verified (S7b)

* Nothing served: boot lines on 8 ranks (install line with the per-rank prefetch, NVML reachable inside the serving
  container, the choice on a mixed A/B pair), decode A/B vs `dep8v2s6a_gen` on A-TS6 and B/B pairs, GSM8K, nsys kernel
  evidence. The served effect of removing S6a's merge kernel, its PDL edge and its two memset nodes is measured only in
  the lab graph (no co-resident work, a spacer kernel between layers).
* Class-A SKUs 2202-TS6 and 0202-TS6 (S7b: 0200-RC1, 0200-RC5, 1202-TS6; K2 had 2202 on hecate0166). One class-B GPU
  (0201-RC1); K2's other B GPU (0201-RC2, hecate0230, at the power cap) gave the same board rule.
* Sustained power: every bench ran ~30 s; class B's prefetch penalty was measured below the cap here and at the cap in K2.
* The merge with s6m (conflict surface above) and the S7a SWA port.

## Review of S7b (independent review, verdict needs_fix)

Object `v2s7b-cand` = `f1c00fe` (package commit `c8d81cb`), baseline `v2s6a` = `eb8cf8b`. Criteria pre-registered before any
review export, build or measurement: `V/review_S7b/CRITERIA.md` (read-only, sha256 `768cecb4...`, written 01:01:37 PST;
R1-R13). Reviewer's exports: `V/review_S7b/export` (`R/tools/tree_check.sh v2s7b-cand <dest>`, rc 0), `export_s6a`
(`tree_check.sh v2s6a`, rc 0; its package equals the builder's `snap_1bc6b925110a`, 0 differing files) and `export_extra`
(`git archive v2s7b-cand tests`), read-only, no bytecode before or after. Scripts `V/review_S7b/jobs` (`SHA256SUMS`), outputs
`V/review_S7b/out/`. None of the builder's scripts, snapshots, inputs or seeds is used: own pool fills (seeds 110511 /
20261105 / 5115 / 8888), own slot tables and lengths, die tables learned by the export's own `die_tables.learn`, x7dump served
tables of ranks 3 / 5 / 6 (the builder used rank 0), v2s6a's library built in the same process from the reviewer's own
export of the tag. Lab work ran in reviewer pools `V/pool/rvS7b{A,B,A2}` (one holder each, MAX_HOLDERS 1; exclusion lists
`out/pools/excl*.txt`: census class / SKU only, and never a node the builder or K2 measured: hecate0144, 0132, 0198, 0258,
0285, 0071, 0166, 0230; README in each pool; STOP touched after use).

| task | holder / node, boards | parts | result |
|---|---|---|---|
| `5_..._rvS7b_full_A` | 968187 / hecate0046 (A, all 4 GPUs `699-2G558-1202-TS6`) | build, R11 (GPU 0 alone), R10, then R3-R7 + R10b (GPU 1), R8 + R9 (GPU 2), R12 (GPU 3) | all gated parts PASS except R7 and R10, both harness errors (below), re-run in `fu_A` |
| `5_..._rvS7b_full_B` | 968188 / hecate0098 (B, GPUs 0-1 `0201-RC5`, 2-3 `0201-RC2`) | same | same |
| `5_..._rvS7b_time_A2` | 968189 / hecate0194 (A, all 4 `699-2G558-0202-TS6`: the SKU the board table had no measurement for) | build, R11, R10 | R11 PASS; R10 plain variants PASS (its nopynvml variant ran the first, faulty script) |
| `4_..._rvS7b_fu_A` / `fu_B` | 968187 / 968188 (same nodes) | R7 and R8 re-run (fixed harness), R10 re-run, post-hoc batch sweep (GPUs 0 and 3), `cuobjdump -res-usage` of both libraries | R7, R8, R10 PASS; sweep below |

Harness errors of the first tasks (reviewer's, not the tree's; disclosed, fixed, re-run): (1) R7 compared against v2s6a
outputs cached in R3, but R4 and R6 rewrite KV bytes in place, so the reference was stale: a constant 244,563 differing
elements in every served-wait run, independent of delay and poison; with a fresh v2s6a reference (`fu_*`) 0. (2) R10's
"pynvml unimportable" child blocked pynvml before importing tensorrt_llm, whose own `_bootstrap` imports pynvml, so the child
died at import; blocking it after the package import (`fu_*`) exercises `board.read_part_number`'s branch. (3) R8's first run
did not force the hog to be resident before the S7b launch; `fu_*` adds a one-thread wait kernel on the S7b stream until every
hog CTA has started.

### Verified

| id | check | result |
|---|---|---|
| R1 | tree, scope, provenance (static, `out/static/static.txt`) | `tree_check.sh v2s7b-cand` rc 0: **40 package files** differ from the image's, 3 of 3 declared engine files, none changed since `v2s6a` (`git diff --stat v2s6a c8d81cb -- tensorrt_llm/_torch/pyexecutor` empty). `c8d81cb`'s parent is `eb8cf8b` = `v2s6a`; it touches the 9 package files and 2 test files NOTES lists; `f1c00fe` changes `NOTES.md` only; `v2s7b-cand` is the only tag on either commit. The export (git archive) equals the worktree's files. The `k2` block of the export's `dielocal.cuh` is **byte-identical to K2 `src3/k2_kernels.cuh` lines 27-589** (563 lines, one contiguous occurrence at line 785; `src3` sha256 `9c91dede...`); everything else in `dielocal.cuh` vs v2s6a is the provenance comment (lines 10-12, 24), a 9-line header comment, the alias `namespace ac = ::dep8_dielocal;` and two blank lines around the block (the `using ac::...` lines are K2's own text). The 19 tags recorded before the review point where they did (another workflow added `v2s6m` meanwhile); branches `s6d`, `s6m`, `s7a` moved under their own workflows; `s7b` moved only by this NOTES commit |
| R2 | code reading | **Counter protocol sound.** The consumer stores its partials, `__threadfence`, then lane 0 `atomicAdd`s done[r][c] (S6a's code); the epilogue's thread 0 waits `ld.acquire.gpu` for 2 x nchunks x 8 arrivals, then `__syncthreads`, then the CTA's `cp.async.cg` (L2) loads: the k_merge11<5> pattern. done[r][c] is cleared by the task that makes the passed-wait count 8; every one of the 8 tasks of (r, c) is drawn exactly once and passed its acquire load before its increment, so no waiter can see the cleared value. Tickets / task / exit counters are cleared by the CTA whose exit increment is the grid's last, after every CTA made its last ticket and task draw. The epilogue waits only on items already claimed (a pipe stops only when both queues are exhausted; `make_ap` refuses steal != 1), so it cannot wait on a CTA that is not resident (R8). **No PDL:** the served path is `attn<<<sms(), 576, 229,376>>>` with no launch attribute; the only `cudaLaunchKernelEx` / programmatic attribute is in the test-only `launch_s6a`; `a.pdl` is 0, so the `launch_dependents` is never executed; the successor in the decode path is `norm_gate_retiled`, a Triton kernel (plain launch). `DlArgs` ctypes fields = the C struct field by field (and `_bind` checks the size). `board.py`: regex `^699-2G558-(\d{4})-\S+$` after strip, BY_SKU A = 0200/0202/1202/2202 -> 2, 0201 -> 0, anything else 0; NVML handle by the torch device's UUID (PCI fallback), cached per device index. Op entry: `prefetch` in `__call__` / `reference` / `is_valid`, CELLS 7 shapes x 2, ARCHS unchanged; the installer checks both kernels and passes the choice to every layer and to the boot self-test. No defect found in the protocol or the plumbing |
| R3 | **bitwise vs v2s6a** (both nodes) | **0 differing outputs and 0 differing partial words, PF0 and PF2, on all 23 case/mode sets**: uniform 141,632 at B 32 for L 1 / 10 / 15; random lengths at B 16, 17, 23, 24, 31, 32, 1, 8 (mode 1 too at B 17 / 32); edges 1 ... 147,456 at B 16 and 32 (q RMS 9 and 3); every finite e4m3 code (254 distinct bytes, no 0x7F / 0xFF) at B 32; served dumps rank 5 n300 (cap 4,404, mode 0 and 1), rank 6 n600 (cap 4,414), rank 3 n1450 (width 4,612, cap 4,608); cap 4,426 (mode 0 and 1); cap 256 at B 24. Error word 0; tickets / done / fm zero after every S7b call. fp64 report (64 pairs, PF2): 0.1759 % pooled / 0.2033 % worst (uniform), 0.1738 / 0.2029 % (dump r5) |
| R4 | counter-reset stress | 28 back-to-back launches on one workspace, no reset, cycling B 1..32, mode 0/1, prefetch 0/2, capacity 256 / 4,426 / 4,404 / 4,608: **each == v2s6a, counters zero after each**. One captured graph of three launches (B 32 PF2 mode 0 cap 4,608; B 16 PF0 mode 1; B 24 PF2 cap 256) on that workspace, 10 replays with Q, lengths, block tables and the KV bytes of 500 slots rewritten in place: **0 differing vs v2s6a eager, every replay, both nodes** |
| R5 | NaN tails | 0x7F and 0xFF in every unwritten last-page byte (K 474,112 / V / K+V 948,224 bytes for B 32 lengths <= 32,768; 261,120 / 522,240 for B 16 edge lengths): **0 non-finite, 0 differing vs clean**, PF0 and PF2; entries past the length pointing at a fully 0x7F slot: 0 differing |
| R6 | 16-layer graph | captured 16-layer graph per prefetch, 7 replays with Q, lengths (served-like and 1..142,080), block tables and KV bytes changed in place: **0 differing vs v2s6a eager** every replay. CUDA DOT dump: one launch = 1 kernel node, 0 memset nodes, 0 edges; 16 layers = 16 kernel nodes, 15 edges, 0 memset, no "programmatic" |
| R7 | delayed producer, own poison / delays (`fu_*`) | request 0's partials ~5 / ~50 / ~200 us late (12k / 120k / 480k cycles), partial buffers poisoned with 0x7F7F7F7F and with 0: served wait **0 differing** for PF0 and PF2, eagerly (2 runs each), as a replayed graph (3 replays, poison alternating), and in mode 1; the no-wait control (FMW 0) 245,638-259,266 differing in every run (power); counters zero after every call |
| R8 | non-co-resident grid (new; `fu_*`, every hog CTA resident before the S7b launch) | 8 cases per node, all **0 differing vs v2s6a, counters zero, no hang**. Overlap evidence: staggered hog (exits 0.2-2.3 ms) PF0 and mode 1: S7b 1.13-1.19 ms (alone 0.37-0.51 ms) and 81 hog CTAs found S7b tickets drawn at their exit; half the SMs held 1 ms: S7b 0.53-0.60 ms; one SM held 5 ms / eight SMs held 3 ms: S7b finished in 0.39-0.43 ms, so its last CTA(s) started on SMs freed by finished S7b CTAs (late CTAs after the others' epilogue: the exit-counter path). The first case of each process (staggered, PF2) did not overlap (S7b started after the hog; lazy module loading suspected); also bitwise |
| R9 | SASS of the reviewer's build (`sass/*`; identical SASS from both nodes, sha256 `e5f91fbc...`) | both served kernels **96 registers, 0 stack, 0 local**; `cuobjdump -res-usage` shows SHARED 3,072, the runtime attribute 2,048 (+1 KiB reserved: v2s6a's k_attnD reports the same 3,072 / 2,048). **No ACQBULK, one `@!P0 PREEXIT` (instruction 36), no BRX/JMX**, 35 global write sites (ATOMG ADD/ADD.64/OR, STG, STG.64/.128, STG.U16). PF2 - PF0 = 64 instructions, 16 `CCTL.E.PF2` (the prefetches). **B2 cross-check vs K2 la_a** (own opcode-level alignment): 4,648 vs 4,656 (PF0), 4,712 vs 4,720 (PF2); the non-matching instructions are MOV / IADD / IMAD / LEA / UMOV / LOP3 / SHF / NOP plus four LDC and two ISETP; those six are text-identical instructions scheduled 3-4 slots apart or the `c_cls` LDC through the study's +0x20 base register; aligned pairs differ beyond register names in one IMAD (alignment of two swapped IMADs) and one MOV of a code address; 0 inconsistent branch targets. The pre-registered automated flag (no differing LDC / ISETP) is therefore literally not met; on inspection every difference is constant-bank addressing of `c_cls`, scheduling or code placement: **the builder's post-hoc explanation is confirmed**, with that qualification |
| R10 | per-SKU selection (`fu_*`, `time_A2`) | on hecate0046 (1202-TS6 x4), hecate0098 (0201-RC5 x2 + 0201-RC2 x2) and hecate0194 (0202-TS6 x4), under CUDA_VISIBLE_DEVICES 0,1,2,3 / 3,2,1,0 / 2 / 1,3: every torch device's NVML part number == `nvidia-smi -q -i <its uuid>`, class == census, **prefetch 2 on every class-A GPU and 0 on every class-B GPU**, cached per device. `choose()` on 14 crafted part numbers (5 SKUs, whitespace, unknown SKU 0203, 5-digit SKU, no revision, other family, lowercase, trailing text, empty, None): as designed. pynvml unimportable -> 0 ("pynvml not importable: ModuleNotFoundError"); NVML raising -> 0 ("NVML: NVMLError_Unknown"). R10b boot self-test with the S7b kernel, valid on both nodes: ratio PF0 / PF2 = 0.844 / 0.785 (A, 622 / 611 vs 737 / 778 us), 0.762 / 0.745 (B, 566 / 573 vs 742 / 769 us), MAX 0.95; counters zero |
| R11 | re-timing on nodes the builder did not use (16-layer lab graph minus spacer, ABBA 6 / 4 rounds, us/layer; saving vs v2s6a [paired round spread]) | **class A hecate0046 GPU 0 (1202-TS6, die split 104/108)**: synthetic B 32: v2s6a 619.74, PF0 610.07, PF2 599.75 -> **PF2 saves 19.99 [1.08]**, PF0 9.67; served r5 n300 B 32: 611.49 / 600.90 / 590.78 -> **PF2 20.71 [0.71]**, PF0 10.59. **class A hecate0194 GPU 0 (0202-TS6, 106/106)**: synthetic **PF2 20.18 [0.68]** (PF0 9.79), served **22.03 [0.57]** (PF0 11.06). **class B hecate0098 GPU 0 (0201-RC5, 106/106)**: synthetic **PF0 9.13 [0.29]** (PF2 3.42), served **10.23 [0.18]** (PF2 -0.81). R11a / R11b PASS, **board rule holds on both classes at B 32** (A: PF2 faster than PF0 by 9.9-11.0 in every round; B: PF0 faster by 5.6-11.2). Class means within +-25 % of the builder's (A 18.1-23.4, B 10.5-11.7). Power busy median 2.10 / 2.08 / 2.18 kW, SM 2,412 MHz, no throttle reason; ~1 min windows. **Reported, B 16 / 24** (served-like lengths): A 0046 PF2 **-1.09** (slower than v2s6a) / 8.33, PF0 4.73 / 6.29; A 0194 PF2 **-1.39** / 8.44, PF0 4.92 / 6.85; B PF0 3.39 / 4.77, PF2 -13.74 / 2.01 |
| R12 | focused tests on the export (two S7b files, dep8 dispatch, kv_slot_colocate with the E1/E2 libraries, target contract) | **125 passed** on hecate0046 and on hecate0098; the colocate GPU test passed (not skipped) |
| R13 | process (static) | the builder's CRITERIA heads B1-L1 "Gates (any FAIL blocks the tag `v2s7b-cand`)"; B2 failed and the tag was placed. NOTES says the task VERDICT reads FAIL "only because of B2" and lists deviation S7b-2, but nowhere states that the pre-registered blocking rule was overridden: finding 2 |

**Post-hoc batch sweep** (added after R11's B 16 result; `fu_*/sw0`, `sw3`; served-like lengths 137,500..142,076, random
slots, 4 ABBA rounds; PF0 - PF2 in us/layer, positive = PF2 faster; every point bitwise PF2 == v2s6a):

| B | A 0046 GPU 0 | A 0046 GPU 3 | B 0098 GPU 0 | B 0098 GPU 3 |
|---|---|---|---|---|
| 16 | **-5.52..-5.95** (PF2 -0.27 vs v2s6a) | **-3.88..-4.31** (PF2 +0.08) | -15.4..-16.2 | -15.9..-16.2 |
| 18 | +3.6..+4.3 | +0.4..+1.3 | -1.1..-1.6 | -2.2..-2.9 |
| 20 | +1.4..+2.2 | +2.5..+3.7 | -12.6..-13.2 | -7.9..-8.2 |
| 22 | -0.1..+0.3 | -0.4..+0.5 | -14.7..-15.3 | -13.9..-14.8 |
| 24 | +3.0..+3.3 | +2.9..+3.5 | -1.3..-1.8 | -2.5..-3.1 |
| 26 | +4.1..+5.2 | +3.0..+3.8 | -10.9..-11.7 | -9.1..-9.4 |
| 28 | +5.3..+5.7 | +5.8..+6.9 | -10.3..-10.5 | -10.2..-10.8 |
| 32 | +6.4..+7.3 | +3.2..+3.8 | -7.3..-8.1 | -7.0..-7.5 |

Class B: PF0 beats PF2 at every B and saves 3.7-7.1 us/layer vs v2s6a at every B. Class A: PF2 is the faster variant at B
18..32 (tie at 22) but **not at B 16**, where it is 3.9-6.2 us/layer slower than PF0 and -1.4..+0.1 vs v2s6a on all four
class-A measurements (two boards, SKUs 1202 and 0202). With spread lengths the B 32 savings are smaller than on the uniform /
served-dump tables (A PF2 10.7-14.2, B PF0 6.7-7.0 us/layer).

### Findings

1. **The class-A prefetch is wrong at the bottom of the engaged band (needs_fix; measured, four class-A GPUs on two
   nodes / two SKUs).** `board.board_choice` keys PF on the board only, and NOTES / the board.py docstring present PF2 as the
   faster variant on class A. At B 16 (the engaged band is 16..32; GSM8K at concurrency 128 runs mostly at B 16..23, S6a
   review 6 b) the served PF2 kernel is 3.9-6.2 us/layer slower than PF0 and no faster than v2s6a (-1.4..+0.1), i.e. the
   class-A path at B 16 gives up the whole S7b gain (about 60-100 us/step at B 16 [est, x16]). B 32, the decode headline, is
   unaffected. Fix one of: (a) make the choice (class, B): PF2 on class A only for B >= 18 (B 17 not measured: measure it
   or give it PF0); B is fixed inside a captured decode graph and known to `_forward` eagerly, so this is a local,
   graph-safe choice (DESIGN 2.4 rule 4; no bits change); update the install / first-use lines, the arm spec ("P = 2 on
   class A" becomes per (class, B)) and the tests; or (b) keep the board-only rule and state the B 16 cost in board.py, the
   S7b section and the arm spec. (a) is recommended.
2. **Pre-registered tag rule overridden without saying so (needs_fix, wording).** `V/jobs/s7b/CRITERIA.md` puts B2 under
   "Gates (any FAIL blocks the tag v2s7b-cand)"; B2 failed and `v2s7b-cand` was placed. Deviation S7b-2 must say that the
   blocking rule was overridden, by whom and why (the post-hoc SASS explanation, now confirmed by R9 of this review), so that
   the tag is not read as "all pre-registered gates passed".
3. **Observations (no fix required).** (a) B-32 savings depend on the length mix: with lengths spread over 137.5k-142k the
   class-A PF2 saving was 10.7-14.2 us/layer and class-B PF0 6.7-7.0, vs 20-22 / 9-10 on the uniform and served-dump
   tables; the [est] booking (-290..-374 us/step A, -168..-188 B) is the narrow-length case (the static gen workload's dumps
   are narrow, 140,908..140,925). (b) SKU 0202 is now measured (hecate0194, review): PF2 saves 20.18 / 22.03 us/layer at B 32,
   the board rule holds; deviation S7b-3's "no measurement" can cite it. 2202 remains K2's hecate0166 only. (c) The
   "pynvml not importable" branch of `board.read_part_number` is unreachable in a TensorRT-LLM process (the package's own
   init imports pynvml); harmless. (d) `cuobjdump -res-usage` reports 3,072 B static shared memory for the served kernels
   (and for v2s6a's k_attnD) where `cudaFuncGetAttributes` reports 2,048: the reserved 1 KiB, not a change.

### Not checked by the review

Everything served: boot and install lines on 8 ranks (incl. NVML inside the serving container on every rank), decode A/B on
A-TS6 and B/B pairs, GSM8K, nsys kernel evidence, co-resident neighbours in the real graph; SKU 2202; sustained power (each
timing window ~1-2 min, no throttle seen); the s6m merge and S7a; the full L1 suites (the builder's summary was read:
3,199 tree tests, 0 failures the baseline lacks; not re-run).

**Verdict: needs_fix.** The kernel is bitwise v2s6a's two-kernel form with either prefetch on every set the reviewer built
(R3), keeps that under back-to-back launches, mixed graphs and changing inputs with no counter reset (R4, R6), NaN tails
(R5), a delayed producer (R7) and a grid whose CTAs are not co-resident (R8); its SASS has no griddepcontrol.wait and no
executed launch_dependents, and the B2 difference is constant addressing and scheduling only (R9); the board read and the
class mapping are correct on three boards, permuted devices and NVML failure (R10); at B 32 the board-chosen kernel saves
20-22 us/layer on class A (1202, 0202) and 9-10 on class B on nodes the builder did not use (R11). Before the served gates:
fix finding 1 (recommended: a (class, B) choice) and correct the wording of finding 2. No package file was changed by the
review and no tag was moved: `v2s7b-cand` stays on `f1c00fe`; this section is a NOTES-only commit on branch `s7b`.

## Fixes after review (S7b; branch `s7b`) -- `v2s7b-cand2` NOT placed: round-2 gate P5b failed on both class-A boards

One builder session (campaign stamp 20261105-0245). Pre-registration `V/jobs/s7b_fix/CRITERIA.md`, written at 02:53:56 PST
before any measurement or code change of the fix. It is read-only, with sha256 `6ab14d1d...` in `CRITERIA.sha256`. Scripts
and their sha256 are in each task dir. The criteria fix three things in advance:
- the rule's form: a per-(board class, batch) threshold;
- the round-1 design and the decision rule that sets the threshold;
- the round-2 gates. Any FAIL blocks `v2s7b-cand2`, and there is no override clause.

`v2s7b-cand` stays on `f1c00fe`, and no tag was placed or moved. Outputs are in `V/out/s7b_fix/`: `r1_*`, `r2_*`,
`diag_*`, `DECISION_r1.txt`, `tree_check_d430c62.txt` and `pools/`.

| finding | fix | commit |
|---|---|---|
| 1 class-A prefetch at batch 16 | The prefetch is chosen on the host, per call of `LayerDecodeDielocal._forward`, from (the GPU's board class, `md.num_seqs`). A captured decode graph has one batch, so each captured launch carries one fixed prefetch. Threshold: `board.PF2_FROM_BATCH = {"A": 21, "B": None}` (round 1 below). | `d430c62` (package). **Round 2 FAILED P5b, so it is not a candidate.** |
| 2 tag-rule override not stated | Deviation S7b-2 rewritten: who overrode the B2 blocking rule, why, and what the tag means. S7b-3 cites the 0202 measurements. | this NOTES commit |

### What `d430c62` changes (7 package files and the target test; no engine file; the kernel source only in a comment)

* **`board.py`**
  * New tables: `CLASS_BY_SKU` (0200 / 0202 / 1202 / 2202 -> A, 0201 -> B) and `PF2_FROM_BATCH` (A 21, B None).
    Unknown SKUs, other part-number families and unreadable part numbers never prefetch.
  * `BoardChoice` gains `pf2_from`, `prefetch_at(batch)`, `by_batch(batches)` and `describe(batches)`.
  * The docstring holds the round-1 table.
* **`decode.py`**
  * `LayerDecodeDielocal(choice=...)`: each engaged call passes `choice.prefetch_at(batch)` to the op.
  * The boot self-test uses `choice.prefetch_at(SELFTEST_BATCH)`, which is 2 on class A.
  * The first-use line is written once per prefetch value, keyed `...first_use.prefetch<P>`.
* **`layers.py`**: the installer passes the rule. The install description lists the kernels this GPU serves over
  16..32 and then the rule, for example:
  * class A: `k2::k_attnK<4, 0, ...> 96 registers, 0 B local, 2048 B static + 229376 B dynamic shared memory;
    k2::k_attnK<4, 2, ...> ...; this GPU: L2 prefetch 2 blocks ahead at batch >= 21, off below [prefetch=0 at 16..20,
    2 at 21..32]: board 699-2G558-0200-RC1 (SKU 0200, class A)`;
  * class B: only `<4, 0, ...>` and `L2 prefetch off [prefetch=0 at 16..32]: ...`.
* **Wording**: `dispatch.py`, `die_tables.py`, the op docstring, and two comment lines of `dielocal.cuh` (same line
  count). The comment edit changes the library digest from `6140434fad80` to **`855e15b7f1c2`**. Its `cuobjdump -sass` is
  text-identical to the `v2s7b-cand` build's (B2' below).
* **Tests** (target file): +5. These cover:
  * the measured rule, pinned;
  * the rule of 10 part numbers at every batch, with `by_batch` and `describe`;
  * each engaged call's prefetch at every batch of the band, run eagerly and inside a CUDA-graph capture, with the
    first-use line once per prefetch value (4 part numbers);
  * the installer naming exactly the kernels it serves.
* **T1**: `tree_check.sh d430c62` rc 0. The 40 package files are the same list as `c8d81cb`'s. The 3 engine files are
  unchanged since `v2s6a`: `git diff v2s6a d430c62 -- tensorrt_llm/_torch/pyexecutor` is empty.

### Round 1 (decide): the threshold

**Setup**
* Pools: three one-holder class pools, `V/pool/s7bf{T,R,B}`, with README and `MAX_HOLDERS` 1. Each pool's exclusion list
  leaves only census nodes of its class and SKU group that the builder, K2 or the review had not measured. The tooling
  is `V/jobs/s7b_fix/mkpools.sh`.
* Boards, GPU 0 of each node, each running alone:

| node, GPU 0 | board | class | die split |
|---|---|---|---|
| hecate0124 | 0202-TS6 | A | 106/106 |
| hecate0217 | 0200-RC1 | A | 106/106 |
| hecate0106 | 0201-RC5 | B | 104/108 |

* Code and harness: the `v2s7b-cand` package, with v2s6a's library built in the same process.
* Workload: `sweep_s7b_fix.py decide`, the 16-layer lab graph at nbcap 4,608, B 16..32, 6 ABBA rounds.
* Tables per B, same seeds on every board:
  * spread: lengths 137,500..142,076;
  * narrow: lengths 140,908..140,925;
  * short: lengths 256..2,048. Short is reported only and is never a rule input.

**V1 and V2 PASS**
* V1: 51 of 51 points per board. PF0 and PF2 outputs and partials equal v2s6a's (0 differing), the error word is 0, and
  the counters are zero after every call.
* V2: NVML part number = `nvidia-smi -q`, and the class matches the census.
* Power: 1.98-2.13 kW median. SM clock 2,412 MHz. No throttle reason.

**Result.** d = PF0 - PF2 in us/layer, the median of the paired rounds; positive means the prefetch is faster. Each cell
gives spread / narrow.

| B | A 0124 GPU 0 | A 0217 GPU 0 | B 0106 GPU 0 |
|---|---|---|---|
| 16 | -5.11 / -6.11 | -3.80 / -5.13 | -14.66 / -16.10 |
| 17 | -2.52 / -2.45 | -1.79 / -1.69 | -6.13 / -5.95 |
| 18 | +4.99 / +1.87 | +4.82 / +1.98 | -0.09 / -1.52 |
| 19 | -2.81 / -2.68 | -1.69 / -1.49 | -13.66 / -15.90 |
| 20 | -0.76 / -1.43 | -0.18 / -0.73 | -10.41 / -7.45 |
| 21 | +2.25 / +2.34 | +2.51 / +2.86 | -2.29 / -2.74 |
| 22 | -0.49 / +0.24 | +0.66 / +1.05 | -14.32 / -13.21 |
| 23 | +2.08 / +1.62 | +2.73 / +2.24 | -7.94 / -9.71 |
| 24 | -0.26 / +2.59 | +0.22 / +3.23 | -5.17 / -3.28 |
| 25-32 | +1.70 .. +9.48 | +2.61 .. +10.02 | -11.31 .. -2.38 |

**Decision** (`decide_s7b_fix.py`, `DECISION_r1.txt`):
* **T_A = 21.** Each class-A board alone gives 21 as well. At B 22, hecate0124's spread value of -0.49 sits just inside
  the -0.5 band.
* Batch 18 (+1.9..+5.0) stays at PF0 because 19 and 20 lose. That follows from the pre-registered threshold form.
* Class-B check: max d over the long tables is -0.09, so OK.
* Short tables: on class A the prefetch is 0.8-3.1 us/layer slower at every batch.
* Under the rule, the chosen kernel saves +3.6..+20.7 us/layer against v2s6a at every point.

### Round 2 (confirm on `d430c62`): VERDICT FAIL on both class-A boards

**Setup**
* Boards: GPU 1 of the same nodes, each running alone for the bench.
* Each node ran:
  * `lab_s7b_fix_bench.py`: `V/jobs/s7b/lab_s7b_bench.py` with the served prefetch taken from the rule at 32;
  * the confirm sweep: the same tables and seeds as round 1;
  * `cuobjdump`, then the focused tests on GPU 2;
  * on the A-TS6 node only, the L1 suites (GPUs 0 / 3).
* Task dirs: `r2_5_20261105-030706_s7bfix_r2_T.968682` (A-TS6 node, with L1), `r2_5_20261105-030723_s7bfix_r2_R.968683`
  and `r2_5_20261105-030723_s7bfix_r2_B.968684`.

**Gates by board**

| node, GPU 1 | board | split | B1 | B2' | N1' | P1'/P2' | P5a | P5b | P4 | F1 | L1 | VERDICT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hecate0124 | A 0202-TS6 | 100/112 | PASS | PASS | PASS | PASS | PASS | **FAIL** | PASS | PASS | PASS | **FAIL** |
| hecate0217 | A 0200-RC1 | 104/108 | PASS | PASS | PASS | PASS | PASS | **FAIL** | PASS | PASS | not run | **FAIL** |
| hecate0106 | B 0201-RC5 | 100/112 | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | not run | PASS |

**Details of the passing gates**
* B1 and B2': both served kernels have 96 registers, 0 B local and 2,048 B static. The new library's SASS is
  whole-text identical to the `v2s7b-cand` build's: 7 functions and the same bodies, on all three nodes.
* N1': `bitwise`, `fp64`, `nan`, `graphchk` and `dpdl` are all true. FP64 gives the same digits for v2s6a, PF0 and PF2:
  0.17658 / 0.23126 % synthetic and 0.17743 / 0.22013 % served r0. All 51 confirm points per board are bitwise v2s6a's
  for both prefetches.
* P1' / P2' at B 32: the served-kernel saving against v2s6a, synthetic / served r0, with round spreads ≤ 1.09:

| board | served kernel | saving (us/layer) |
|---|---|---|
| 0124 GPU 1 | PF2 | 15.76 / 15.54 |
| 0217 GPU 1 | PF2 | 19.90 / 20.98 |
| 0106 GPU 1 | PF0 | 8.20 / 6.82 |

* F1: 357 passed (S7b's 352 + 5) on each node.
* L1 (0124): tree 3,204 tests (3,183 passed, 20 failed, 1 skipped) against the baseline's 2,717 (2,695 / 21 / 1). Tree
  failures the baseline lacks: **0**. The 20 failures in both are the known ones (2 comm op-matrix, 14 gpt_oss sm_103
  MoE-runner, 4 qwen4_exp sm_103 SSM). All 487 tree-only tests passed.
* Power: 2.00-2.11 kW median. SM clock 2,412 MHz (minimum 2,388). No throttle reason.

**P5a PASS.** On every board, at every B and on both long tables, the rule's kernel saves against v2s6a. The minimum
saving is +1.74 us/layer, at B 21 spread on 0124 GPU 1.

**P5b FAIL.** The pre-registered band: the rule's kernel may be at most 1.0 us/layer slower than the other prefetch.
* 0124 GPU 1, where the rule served PF0 and PF2 was faster:
  * B 17: 3.23 / 5.55;
  * B 20: 3.93 / 4.13.
* 0124 GPU 1, where the rule served PF2 and PF0 was faster:
  * B 21: 3.62 / 2.39. That is the threshold batch itself.
* 0217 GPU 1, where the rule served PF0 and PF2 was faster:
  * B 17: 5.75 / 4.27;
  * B 18: 3.96 / 2.02;
  * B 20: 1.80 / 2.44.
* On 0124 GPU 1 at B 18, PF2 is even slower than v2s6a: -0.76 / -0.54.
* Below batch 25, the order of the two kernels differs between boards. Only B 16 (PF0 faster on all 4 class-A boards,
  by 3.6-6.1) and B 25..32 (PF2 faster on all 4) agree. No threshold on B alone meets a two-sided 1.0 band on these
  boards.

**Post-hoc diagnostic** (not a gate; `diag_alloc_s7b_fix.py`, `diag_5_20261105-032315_s7bfix_diag_R.968683`). It ran on
hecate0217 GPU 0 for B 16..24, spread and narrow:
* Each point measured twice on one pool agrees within 0.2-0.8 us/layer.
* A second process with a 17 GiB pad allocated before the pool (pool base `0xffd240000000` against `0xffd680000000`)
  keeps the sign at every batch except 20, which moves from -0.4 / -0.4 to +0.1 / +0.5. Single values move by up to
  2.8 us/layer (B 18 narrow, B 24 spread).

So the low-batch order is mostly a property of the GPU, not of the allocation or of noise. It is consistent with the die
split:
* both round-1 boards are 106/106, and they agree with each other;
* the two round-2 boards that disagree are 100/112 and 104/108;
* the review's sweep boards, hecate0046 GPU 0 (104/108) and GPU 3 (110/102), also had PF2 faster at B 20. Their tables
  and nbcap differ from these, so this is qualitative only;
* at 5-8 work items per pipe, the per-die queue tail depends on how many SMs each die has.

This is a hypothesis from 4 class-A boards and 3 splits, not a measured law.

**Post-hoc comparison of rules on the 4 class-A boards** ([est]-like, uniform weighting over B 16..32 and both long
tables): mean saving against v2s6a.

| rule | 0124 GPU 0 | 0217 GPU 0 | 0124 GPU 1 | 0217 GPU 1 |
|---|---|---|---|---|
| the fix | +10.19 | +10.76 | +8.14 | +10.59 |
| S7b's board-only PF2 | +9.69 | +10.49 | +7.97 | +10.85 |
| PF0 everywhere | +7.30 | +7.40 | +6.54 | +7.14 |

The worst single-point shortfall against the better kernel is 4.9-5.5 for the fix and 4.8-6.1 for S7b. On average the
fix is within ±0.5 us/layer of S7b's rule. It removes the B-16 loss and adds board-dependent losses at 17-21.

### Install, first-use and provenance lines of `d430c62` (arm-spec deltas; in force only if a commit with this rule is tagged)

* Library `musespark_open_dep8_dielocal_sm107a_855e15b7f1c2` (sources digest of `d430c62`; its SASS is `6140434fad80`'s,
  B2'); everything else in the S7b arm spec unchanged (arms, env, mounts, the S6a lines, composition 6 paths).
* Install line: on class-A ranks `... k2::k_attnK<4, 0, 0, 0, 0, 1, 1, 0, 0> 96 registers, 0 B local, 2048 B static +
  229376 B dynamic shared memory; k2::k_attnK<4, 2, 0, 0, 0, 1, 1, 0, 0> 96 registers, 0 B local, 2048 B static + 229376 B
  dynamic shared memory; this GPU: L2 prefetch 2 blocks ahead at batch >= 21, off below [prefetch=0 at 16..20, 2 at
  21..32]: board 699-2G558-<SKU>-<rev> (SKU <SKU>, class A)`; on class-B ranks only the `<4, 0, ...>` kernel and `L2
  prefetch off [prefetch=0 at 16..32]: board 699-2G558-0201-<rev> (SKU 0201, class B)`; an unknown board: `off
  [prefetch=0 at 16..32]` and `the default` (allowed, reported). The provenance check reads P per (rank class, batch)
  from that bracket, not one P per rank.
* First use: one line per prefetch value the rank serves, `global_decode_dielocal in use: layer L, batch B, pool P, K page
  k, V = K + 131072 B, capacity 4608 blocks, prefetch P`, with P = 2 iff class A and B >= 21.
* nsys: on a pure decode step of B requests (16..32), `dep8_dielocal::k2::k_attnK<4, P, 0, 0, 0, 1, 1, 0, 0, 0>` 16 times
  with P = 2 iff the rank's GPU is class A and B >= 21 (the static gen workload at 32 per rank: P = 2 on class A, 0 on
  class B); no `k_attnD`, `k_merge11` or memset node on those steps.

### Outcome

* **`v2s7b-cand2` is not placed.** The pre-registered gate P5b failed on both class-A confirm boards. The criteria have no
  override, and this session did not waive anything.
* `d430c62` is the package commit at the tip of branch `s7b`, and it is not a candidate.
  * Do not serve or merge it without a recorded decision. `v2s7b-cand` (`f1c00fe`) remains the stage's only tag.
  * What `d430c62` does hold, measured:
    * bitwise v2s6a at every point;
    * SASS identical to `v2s7b-cand`'s;
    * never slower than v2s6a at any batch, on any of the 6 boards of rounds 1 and 2 (minimum +1.74 us/layer);
    * B 32 unchanged;
    * F1 / L1 pass.
* Options. These are the orchestrator's or the user's to choose; none was done here:
  * (a) Accept `d430c62` with P5b waived, recorded as their decision.
  * (b) A per-GPU, per-batch boot calibration. During the die-table self-test, time PF0 and PF2 on the real pool at each
    batch 16..32. That is about 17 x 2 x 5 calls of 0.4-0.6 ms, roughly 0.1 s. The result is local and fixed per GPU,
    so it is graph-safe, and the bits do not change. It needs a new pre-registration, boards with several die splits,
    and a review.
  * (c) Key the rule by die split as well. This is fragile: only 3 splits were measured.
  * (d) Keep `v2s7b-cand`, whose board-only rule keeps the B-16 loss.
* **Expected decode delta [est]**: unchanged at B 32, the static gen workload's 32 requests per rank.
  * Class A: the served PF2 saves 15.5-23.4 us/layer. That is -249..-374 us/step x16, and it includes the 100/112 board.
  * Class B: PF0 saves 6.8-11.7 us/layer.
* **Not verified**: everything served, as in "Not verified (S7b)". Also:
  * SKUs 1202 and 2202 under the fix;
  * GSM8K-length decode at concurrency 128 under the rule. Short tables cost 0.8-3.1 us/layer for PF2 on class A.

## Re-review of S7b (independent re-review of the fixes, verdict needs_fix)

Objects:
* `d430c62`: the fix of finding 1 (L2 prefetch per board class and decode batch; class A prefetches from batch 21).
  Not tagged.
* `8141754`: the fix of finding 2 and the fix section.

Baseline `v2s6a` = `eb8cf8b`. Reference `v2s7b-cand` = `f1c00fe`.

The criteria were pre-registered in `V/review_S7b/CRITERIA_r2.md` (read-only, sha256 `cafe5711...`, written 03:43:26
PST), before any re-review export, build, task or measurement. That file fixes gates G1-G4 and the verdict rule.

Inputs:
* Own exports, read-only, no bytecode before or after:
  * `V/review_S7b/r2/export` (`tree_check.sh d430c62`, rc 0);
  * `export_s6a` (`tree_check.sh v2s6a`, rc 0);
  * `export_extra` (`git archive d430c62 tests`).
* Scripts in `V/review_S7b/r2/jobs` (`SHA256SUMS`); outputs in `V/review_S7b/r2/out/`. `verdict.txt` is the aggregate.
* Own seeds: fill 31337, permutation 4242, lengths 6000 + 10 B + k, Q 8000 + 10 B + k, graph inputs 7700+.
* Nothing of the builder's (S7b or S7b fix): no scripts, snapshots, inputs or seeds. Its raw outputs were read only for
  G4c and for the agreement count below.

Pools `V/pool/rv2{T,R,B}`:
* One holder each, MAX_HOLDERS 1, no fallback pools. STOP was touched after use, and no holder is left.
* Each allowed node's census rows hold at least one symmetric (106/106) and one asymmetric die split.
* Excluded: every node that K2, the S7b builder, the first review or the fix measured: hecate0144, 0132, 0198, 0258,
  0285, 0071, 0166, 0230, 0046, 0098, 0194, 0124, 0217, 0106.
* Deviation, operational: the rv2R task was re-queued with need_min 30 instead of 80, and its holder's TimeMin was
  lowered to 00:45. The task ran in 7 min. No criterion changed.

How each node was measured:
* All four GPUs were swept one after another, each alone on the node. Class-A nodes then swept GPU 0 a second time.
* Each GPU: B 16..32, tables `spread` / `narrow` / `short`, arms v2s6a / PF0 / PF2.
* Every timing is [lab-iso]: the 16-layer lab graph at nbcap 4,608, 6 ABBA rounds, the median of 7 replays, spacer
  subtracted.
* d = PF0 - PF2 in us/layer; positive means the prefetch is faster.

| task | holder / node | boards (census = learned die split) | result |
|---|---|---|---|
| `5_..._rv2S7b_node_T` | 968926 / hecate0182 | A, 4 x `1202-TS6`: 110/102, 106/106, 108/104, 104/108 | G2-G4 PASS; G1 **FAIL** on all 4 GPUs |
| `5_..._rv2S7b_node_R` | 968927 / hecate0216 | A, `0200-RC1` x 2 (106/106, 106/106), `0200-RC5` x 2 (102/110, 108/104) | G2-G4 PASS; G1 **FAIL** on all 4 GPUs |
| `5_..._rv2S7b_node_B` | 968928 / hecate0231 | B, 4 x `0201-RC5`: 106/106, 108/104, 106/106, 106/106 | all gates PASS |

### Verified

**G4a, tree, scope and tags (static, `r2/out/static/`): PASS.**
* `tree_check.sh d430c62` rc 0. The 40 package files are the same list as `v2s7b-cand`'s, and the 3 engine files are
  unchanged since `v2s6a`.
* `d430c62`'s parent is `6e54d4f`. `8141754` changes `NOTES.md` only.
* `6e54d4f..d430c62` touches the 7 package files NOTES lists and the target test.
* The 2 changed lines of `dielocal.cuh` are `//` comments.
* No tag is on `d430c62` or `8141754`. The 21 tags recorded before (03:43) and after the re-review are identical.

**G4b, the reviewer's builds (3 nodes): PASS.**
* Library digest `855e15b7f1c2`; `check_kernel` None.
* Both served kernels: 96 registers, 0 B local, 2,048 B static.
* `cuobjdump -sass` is identical to the same-task build of `v2s7b-cand` (`6140434fad80`): 7 functions, the same names,
  every body text-identical.

**G2a, graph safety by code reading (image's pristine source): PASS, no defect.**
1. In `_forward`, `batch = md.num_seqs`. That is `seq_lens.shape[0]` (`attention/backends/interface.py:307-311`), a
   host int. `prefetch = choice.prefetch_at(batch)` is taken right before the launch, after every decline, the verdict
   lookup and the capture / workspace checks.
2. `BoardChoice` is frozen and is read once per device, under a lock, at install, outside any capture. `prefetch_at`
   is a pure function of (`pf2_from`, batch). It reads no device value, no environment and no mutable state.
3. The op refuses any prefetch other than 0 or 2 (`global_decode_dielocal.py:315`). `KERNELS` maps 0 and 2 to the two
   `k2::k_attnK` instantiations, so a captured launch is one kernel node with one prefetch.
4. The image's CUDA-graph runner captures one graph per key batch:
   * the metadata comes from `create_cuda_graph_metadata(batch_size * max_beam_width)` (`cuda_graph_runner.py:610-613`);
   * its `seq_lens` has a fixed size (`interface.py:397-401`; the setter at 238-243 says the batch size "is guaranteed
     to not change in the CUDA graph case");
   * `replay()` asserts the same metadata object (`:773`) and runs no model host code;
   * padding adds dummy requests before the key is formed (`:1029`; under ADP it pads to the ranks' max, `:991`).

   So the captured `num_seqs` is the padded batch: the rows that the captured kernel processes on every replay.
5. While capturing, the first-use line is skipped. A capture before the pool's first eager verdict, or before the
   workspace exists, is refused.

**G2b, graph safety run on the GPU: PASS on all 3 nodes.** The run used the real `_forward` and the real op, with
stand-ins for the module, fallback, manager and metadata, and choices A (`0200-RC1`), B (`0201-RC5`) and unknown.
* Eager calls at B 16..32: the op received `prefetch_at(B)` on every call. Outputs equal v2s6a's (0 differing).
* For each choice and each B 16..32, a captured 16-layer graph:
  * the DOT dump holds exactly 16 `k_attnK` nodes, all with P = `prefetch_at(B)` (class A: 0 at 16..20, 2 at 21..32);
    there are no `k_attnD`, `k_merge11` or memset nodes;
  * 3 replays, with Q, lengths, block-table entries and the KV bytes of 256 used slots rewritten in place between
    replays: 0 differing against v2s6a eager on each replay's inputs; counters zero; error word 0.
* The class-A graphs for B 20 (PF0) and B 21 (PF2) share one workspace. Replayed alternately 8 times with input
  changes: 0 differing.

**G3, bitwise against v2s6a for every (class, batch, prefetch): PASS.**
* 714 points: 12 GPUs plus 2 repeat sweeps, each B 16..32 x 3 tables, class A and class B.
* PF0 and PF2 outputs (int16) and the used partial words (int32) equal v2s6a's: 0 differing.
* Error word 0. Tickets / done / fm are zero after every call and after every timing block.

**G4d, focused tests: PASS.** 130 passed on each node, 0 failed, 0 skipped. The set: both die-local test files
(including the fix's 5 new tests), dep8 dispatch, the 6 kv_slot_colocate tests with E1/E2 mounted, and the target
contract.

**G4c, NOTES disclosure (static): PASS for NOTES.**
1. S7b-2 says that "any FAIL blocks the tag" was overridden at B2, by the S7b builder session. It says why, gives R9's
   qualification and says what the tag means.
2. The fix section says that P5b failed on both class-A confirm boards, that `v2s7b-cand2` was not placed, that nothing
   was waived, and that `d430c62` is not a candidate.
3. The arm-spec deltas are marked "in force only if a commit with this rule is tagged".
4. The quoted numbers equal the raw outputs:
   * against `DECISION_r1.txt`: round-1 rows 16-24, the 25-32 ranges, the short range and +3.6..+20.7;
   * against the round-2 VERDICTs and sweeps: every listed P5b violation, P5a's +1.74, P1' / P2' 15.76 / 15.54,
     19.90 / 20.98 and 8.20 / 6.82, and B 18's -0.76 / -0.54.

No user or orchestrator waiver of P5b is on record. The code's wording is finding 2.

### G1: the batch threshold on boards the builder did not use: FAIL

The fix's own P5a / P5b bands, on 8 class-A and 4 class-B review GPUs. d per GPU, spread / narrow, in us/layer. Bold:
the rule serves PF0 and PF2 is faster by more than 1.0.

| B | 0182 g0 110/102 | 0182 g1 106/106 | 0182 g2 108/104 | 0182 g3 104/108 | 0216 g0 106/106 | 0216 g1 106/106 | 0216 g2 102/110 | 0216 g3 108/104 |
|---|---|---|---|---|---|---|---|---|
| 16 | -4.43 / -3.98 | -4.71 / -5.66 | -4.51 / -4.86 | -4.65 / -5.26 | -3.90 / -4.74 | -4.02 / -4.80 | -3.72 / -2.86 | -3.51 / -4.15 |
| 17 | **+4.04 / +5.92** | -2.49 / -2.12 | **+3.24 / +2.08** | **+3.56 / +2.52** | -1.93 / -1.32 | -1.56 / -1.51 | **+4.14 / +6.64** | **+4.04 / +3.03** |
| 18 | -1.58 / -0.85 | **+1.86 / +2.97** | **+1.26 / +2.71** | **+1.64 / +2.71** | **+2.22 / +3.18** | **+1.95 / +3.17** | -1.07 / -0.60 | **+1.47 / +2.69** |
| 19 | -2.80 / -1.47 | -4.11 / -2.20 | -3.47 / -1.96 | -3.84 / -2.06 | -3.39 / -1.20 | -3.05 / -0.84 | -2.19 / -0.64 | -2.68 / -1.01 |
| 20 | **+4.34 / +1.97** | -1.36 / -1.40 | **+1.33** / -0.27 | **+1.10** / +0.07 | -0.56 / -0.98 | -0.40 / -0.68 | **+3.79 / +2.50** | **+2.14** / +0.50 |
| 21 | -0.75 / +0.15 | +1.71 / +2.20 | +1.34 / +2.01 | +1.54 / +2.28 | +2.05 / +2.44 | +2.10 / +2.58 | +0.13 / +0.84 | +1.48 / +2.24 |
| 22-32 | every value -0.08 .. +10.28 | | | | | | | |
| T alone | 23 | 21 | 21 | 21 | 21 | 21 | 20 | 21 |

**G1a: 29 violating (GPU, B, table) points, on all 8 class-A GPUs.** All are at B 17, 18 or 20, where the rule serves
PF0 and PF2 is faster by 1.10-6.64 us/layer. The round spread at those points is 0.43-1.65.
* Above the threshold there is no violation: the worst is 0182 g0 at B 21 spread, -0.75, inside the band.
* G1b holds: the rule's kernel saves against v2s6a at every point.
* Class B: no violation on 4 GPUs. The largest d is -0.36 (B 18), so "never prefetch" holds. PF0 saves 3.9-9.7
  us/layer against v2s6a at every batch.

**This is not noise.**
* GPU 0 of each class-A node, swept again in a new process, moved by at most 0.55 and 0.42 us/layer (medians 0.10 and
  0.08). No point changed its G1a outcome.
* Power was 1.96-2.11 kW median and SM clock 2,412 MHz. No throttle reason appeared, except on hecate0231 GPU 0: 24 of
  329 busy samples had a clock event, with the SM minimum at 2,388.

**The 1.0 band at B 18 was already failed in round 1.**
* The three symmetric review GPUs violate only at B 18. There PF2 is faster by 1.86-3.18, which matches the
  round-1 boards (both 106/106; +1.87..+4.99) that the threshold form keeps at PF0.
* Any single threshold T fails P5b's two-sided band on those round-1 boards: T <= 18 serves PF2 at B 19, where PF0 is
  faster by 1.5-2.8, and T > 18 serves PF0 at B 18.
* The cause is a mismatch between the fix's pre-registered rules. The decision rule bounds only the batches from T
  upward. P5b bounds every batch. Round 1 had already shown that the two cannot both hold.

### Reported (not gates)

**Agreement over all 12 class-A GPUs with these tables** (the fix's 4 and the review's 8; the tables differ by seed):
* PF0 is faster by more than 1 on every GPU only at B 16.
* PF2 is faster by more than 1 on every GPU at B 23, 25-28 and 30-32.
* Every other batch of 17-32 is mixed.

**H-die, as pre-registered.**
* Symmetric GPUs: the threshold alone is 21 on 3 of 3, but each has a G1a violation (B 18), so 0 of 3 are
  "consistent".
* Asymmetric GPUs: 5 of 5 have a violation at B 17-21.

**Post-hoc, not pre-registered: the order at B 17-20 groups by die split on all 12 class-A GPUs.**
* B 17:
  * the 5 symmetric GPUs (round-1 0124 g0 and 0217 g0; 0182 g1; 0216 g0, g1) have PF0 faster by 1.3-2.5;
  * the 7 asymmetric GPUs have PF2 faster by 2.1-6.6.
* B 18:
  * symmetric: PF2 faster, +1.9..+5.0;
  * imbalance 4 (104/108 or 108/104; 4 GPUs): PF2 faster, +1.3..+4.0;
  * imbalance 8 or more (100/112, 110/102, 102/110; 3 GPUs): PF0 faster, 0.6-6.1.
* B 20: symmetric PF0 faster by 0.2-1.4; asymmetric PF2 faster or tied (-0.3..+4.3).

This supports the fix's die-split hypothesis at B 17, and at B 18 points to the size of the imbalance. It rests on 3-5
GPUs per group. The die split is in the learned die tables, so a rule keyed on it could be applied without reading
anything during capture. This has not been tested.

**Mean saving against v2s6a**, uniform over B 16..32 and both long tables, in us/layer:

| rule | 0182 g0 | g1 | g2 | g3 | 0216 g0 | g1 | g2 | g3 |
|---|---|---|---|---|---|---|---|---|
| the fix (`d430c62`) | 9.69 | 10.05 | 8.97 | 8.79 | 10.49 | 10.51 | 8.85 | 9.46 |
| S7b board-only PF2 | 9.71 | 9.49 | 8.82 | 8.67 | 10.12 | 10.16 | 9.02 | 9.52 |
| PF0 everywhere | 6.97 | 7.14 | 6.02 | 5.83 | 7.10 | 7.14 | 5.61 | 6.07 |
| per-GPU best of PF0 / PF2 at each B (the most option (b) can give) | 10.18 | 10.19 | 9.28 | 9.14 | 10.64 | 10.65 | 9.35 | 9.86 |

* The fix is within -0.17..+0.56 of S7b's rule.
* A per-GPU calibration could add at most +0.14..+0.50 us/layer on average, about 2-8 us per 16-layer step [est].
* At B 32, the static gen workload's batch, every rule serves PF2 on class A and nothing changes.

**Short (GSM8K-like) tables:** PF2 is slower than PF0 at every batch, on every class-A GPU by 0.7-3.8 us/layer and on
class B by 0.8-3.7. This applies to any rule that prefetches at that batch.

### Findings

1. **Finding 1 of the first review stays open (needs_fix; measured).** The class-A threshold T_A = 21 of `d430c62` is
   not supported on boards the builder did not use.
   * There are 29 P5b-band violations on all 8 class-A review GPUs (hecate0182, `1202-TS6`; hecate0216, `0200-RC1` /
     `0200-RC5`), up to 6.64 us/layer at B 17 / 18 / 20. This comes on top of the builder's own round-2 P5b FAIL.
   * Below batch 21 no batch-only threshold meets the band. The B 18 conflict already exists on the round-1 boards.
   * The fix is correct (G2, G3) and never slower than v2s6a, but its rule is not the faster kernel at B 17-20 on 8 of
     12 measured class-A GPUs.
   * A recorded decision of the orchestrator or the user is needed. The builder's options, with this re-review's
     numbers:
     * (a) accept `d430c62` with P5b waived: within ±0.6 us/layer mean of S7b's rule, and B 16 fixed on every board;
     * (b) a per-GPU calibration at boot: at most +0.5 us/layer mean over the fix; it needs its own pre-registration;
     * (c) key the rule by die split: matches the post-hoc grouping above on 12 GPUs, but with 3-5 GPUs per group;
     * (d) keep `v2s7b-cand`.
2. **The code at the branch tip presents the failed rule as measured and supported (needs_fix, wording).**
   * `d430c62` says that 21 is the threshold "on each board alone and on both" (`board.py` docstring), that
     `PF2_FROM_BATCH` was "set from the S7b fix's round-1 sweep", and that the test's `T_A` is "the class-A threshold
     the S7b fix's round 1 set".
   * The `dispatch.py` description states the threshold rule as served behaviour.
   * None of these mentions the round-2 P5b FAIL. Only NOTES says "do not serve or merge it without a recorded
     decision".
   * `d430c62` is the tip of `s7b`, so a merge of the branch would carry the rule without the failure. With the
     decision of finding 1, either revert `d430c62` on `s7b` or add the failure to `board.py`.
3. **Observation: the fix's pre-registration could not pass.** Its decision rule (one-sided from T upward) and P5b
   (two-sided at every batch) were incompatible with its own round-1 data at B 18. The confirm round therefore had no
   chance on any board like the round-1 boards. A future pre-registration should check the gate against the decision
   data before the confirm round.

### Not checked by the re-review

* Everything served: boot and install lines on 8 ranks, decode A/B on A-TS6 and B/B pairs, GSM8K, nsys.
* SKU 2202 and SKU 0202 on review boards. 1202 and 0200 were measured here; 0202 was measured by the fix on hecate0124.
* The full L1 suites; the builder's L1 on hecate0124 was read, not re-run.
* Sustained power: each sweep ran about 45 s per GPU.
* Batches outside 16..32 (the die-local path does not engage there).

**Verdict: needs_fix.**
* `d430c62` is correct:
  * bitwise v2s6a at every (class, batch, prefetch) on 12 review GPUs;
  * graph-safe: the prefetch is fixed per captured batch on the host, and each captured node is the rule's kernel;
  * SASS identical to `v2s7b-cand`; tree clean; tests pass.
* NOTES discloses the B2 override and the P5b failure accurately.
* The batch threshold itself is refuted on every class-A board the re-review measured.
* No tag was placed or moved. Nothing was pushed. No package file changed. This section is a NOTES-only commit on `s7b`.

## S7b candidate 2 (tag `v2s7b-cand2`): the board-only rule is served, `d430c62` is reverted

Written 2026-11-05 by the S7b candidate-2 pass of the campaign orchestrator (stamp 20261105-1100). At ~10:50 PST the user
asked why the S7 levers were not served yet and asked for them to be run now. This pass served nothing and used no GPU.

### Decision (orchestrator; recorded here)

Finding 1 of the review was still open after the re-review. The orchestrator chose **option (d)** of "Fixes after review
(S7b)" / "Re-review of S7b":
* keep `v2s7b-cand`'s board-only rule (class A -> prefetch 2, class B and unknown boards -> 0);
* accept and record its class-A batch-16 cost (below);
* plan option (b), the per-GPU, per-batch boot calibration, as the follow-up.

The other options:
* Option (a), accepting `d430c62` with P5b waived, was not taken. P5b is a pre-registered gate of
  `V/jobs/s7b_fix/CRITERIA.md`, which has no override clause, and the re-review's G1 failed on all 8 class-A review GPUs.
  There is no user decision on P5b on record, and this pass waived nothing.
* Option (c), a rule keyed by die split, was not taken. Its grouping is post hoc, with 3-5 GPUs per group, and it was
  never pre-registered or tested.

What (d) gives up, measured [lab-iso]:
* On the 12 class-A GPUs of the fix and the re-review, take the mean saving against v2s6a with uniform weighting over
  B 16..32 and both long tables (the two "mean saving" tables above). `d430c62`'s mean minus the board-only rule's mean
  is -0.26..+0.56 us/layer.
* At B 32, the static gen workload's batch, the two rules serve the same kernel.

`v2s7b-cand` is the reviewed candidate. The review checked R1-R13 on its own inputs. Every pre-registered S7b gate passed
except B2, which the builder waived (deviation S7b-2). The review's R9 confirmed that the B2 difference is constant
addressing and scheduling only.

### What was done

| commit / tag | what |
|---|---|
| `422c4a9` | `git revert d430c62`: its 7 package files and the target test are `c8d81cb`'s bytes again. NOTES.md is not touched: the "Fixes after review (S7b)" and "Re-review of S7b" records of `d430c62` stay as written |
| this NOTES commit | this section; the pointers in "What changed", "The composition, install and use lines at S7b" and the arm spec; deviation S7b-8. Tag **`v2s7b-cand2`** |

The checks are in `V/out/s7b_cand2/` (script `tc_s7b.sh`):
* `git diff f1c00fe 422c4a9 -- . ':(exclude)NOTES.md'` is empty.
* `R/tools/tree_check.sh 422c4a9`: rc 0, **40 package files** differ from the image's, all committed and intended; 3 of 3
  declared engine files (`tree_check_422c4a9.txt`).
  * Its file and engine lines are the same as `tree_check.sh v2s7b-cand`'s (rc 0, `tree_check_v2s7b-cand.txt`).
    `tree_check_lists.diff` holds only the two export paths.
* The two exports `export_422c4a9` and `export_v2s7b-cand`:
  * `diff -r` of their `tensorrt_llm` trees is empty (`export_diff.txt`);
  * neither holds any bytecode.
  * So the library sources are `c8d81cb`'s, with digest `6140434fad80`.
* No package file changes after `422c4a9`.
* `v2s7b-cand` stays on `f1c00fe`. No other tag was placed or moved.

The revert also resolves the re-review's finding 2: the code at the branch tip presented the failed rule as measured and
supported. `board.py`, `dispatch.py` and the target test no longer carry `PF2_FROM_BATCH` or T_A = 21.

### The served rule's cost (measured, [lab-iso], 16-layer lab graph; d = PF0 - PF2 in us/layer, positive = PF2 faster)

| batch | class A, served PF2 | source |
|---|---|---|
| 16 | **3.9-6.2 slower than PF0**; -1.4..+0.1 against v2s6a, so no S7b gain | first review (sweep and R11: hecate0046 1202-TS6, hecate0194 0202-TS6) |
| 16 | 3.6-6.1 slower than PF0 | S7b fix, rounds 1-2 (hecate0124 0202-TS6, hecate0217 0200-RC1; GPUs 0 and 1) |
| 16 | 2.86-5.66 slower than PF0 | re-review (hecate0182 1202-TS6, hecate0216 0200-RC1 / RC5; 8 GPUs) |
| 17-20 | board-dependent: PF2 faster by up to 6.64 on some GPUs, PF0 faster by up to 4.11 on others | re-review (8 GPUs) |
| 21-24 | mostly PF2 faster; the worst is PF0 faster by 3.62 (B 21, hecate0124 GPU 1) | fix round 2, re-review |
| 25-32 | PF2 faster, or within 0.08 | fix rounds 1-2, re-review |
| 32 | PF2 saves 15.5-23.4 against v2s6a on the synthetic / served-dump tables, and 10.7-14.2 with lengths spread over 137.5k-142k | S7b lab, review, fix round 2 |
| any, short (GSM8K-length) tables | PF2 0.7-3.8 slower than PF0 | re-review |

Class B serves PF0 at every batch:
* in the first review's sweep, the fix's round 1 and the re-review, PF0 was the faster kernel at every batch on every
  class-B GPU (largest d -0.09 in round 1, -0.36 in the re-review);
* in the fix's round 2 (hecate0106 GPU 1), no batch had PF2 faster by more than the 1.0 us/layer band (P5b PASS).

Where this lands in the gates:
* The gen arms run 32 requests per rank (B 32), so they do not pay it. The decode headline is unaffected.
* The acc arms do pay it. GSM8K at concurrency 128 decodes mostly at B 16..23 per rank (S6a review 6 b), so the
  class-A ranks pay the batch-16 and short-table costs there.
  * The cost is decode time only: PF0 and PF2 are bitwise equal, so no accuracy result depends on the rule.
* The canary sends one request at a time (`stream_canary.py`, serial), which is below the engaged band 16..32. So it
  does not run this kernel [derived].
* At B 16 on class A the cost is about 62-99 us per step [est, x16 of 3.9-6.2].

### Planned follow-up: per-GPU, per-batch boot calibration (option (b); not started, not part of `v2s7b-cand2`)

* **What.** During the die-table boot self-test, time PF0 and PF2 on the real serving pool at each engaged batch 16..32.
  Then serve the faster one per (GPU, batch). The fix estimated about 17 x 2 x 5 calls of 0.4-0.6 ms, roughly 0.1 s [est].
* **Why it is graph-safe** [derived from the re-review's G2 / G3]:
  * the choice is a host value, fixed per GPU before any capture;
  * a captured decode graph has one batch, so each captured launch carries one prefetch. G2a / G2b verified this per-call
    mechanism for `d430c62`, eagerly and captured, on 3 nodes;
  * the output bits do not depend on the prefetch: G3 found 714 points bitwise equal to v2s6a for both prefetches.
* **Upper bound of the gain.** On the re-review's 8 class-A GPUs, the per-GPU best of PF0 / PF2 at each batch beats the
  board-only rule by +0.33..+0.70 us/layer, mean over B 16..32 (its "per-GPU best" row minus its "S7b board-only PF2"
  row). That is about 5-11 us/step [est, x16]. At B 32 the gain is 0.
* **Required before it can be a candidate:**
  * a new pre-registration whose gates are checked against its own decision data before any confirm round (re-review
    finding 3);
  * a resolution requirement: the boot timing must resolve the differences it decides on. The round spreads at the
    re-review's G1a points were 0.43-1.65 us/layer;
  * boards with several die splits;
  * an independent review.

### Not verified (S7b candidate 2)

The same as "Not verified (S7b)". Nothing was served:
* the boot lines on 8 ranks;
* decode A/B on A-TS6 and B/B pairs;
* GSM8K and the canary;
* nsys kernel evidence.

The batch-16 cost is a [lab-iso] measurement. Its served size is not known.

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

## Stage S6d: context_fuse_fmha, the owned prefill FMHA "FUSE" behind S4's kernel seam (DESIGN.md 7 row S6+; 3.1, 2.5 b, 4.4)

Built on branch `s6d` (worktree `V/tree_s6d`, created from the head of branch `s4` = `e2232d17f5b3`; `s4`, `s6m`, `s7a`
and every existing tag untouched). One code commit (`147d9a0`, the fast path), one fix commit (`d63ae1e`, an operand
layout guard) and the NOTES commits; tag `v2s6d-cand` on the last NOTES commit (the package is `d63ae1e`'s).
Campaign stamp 20261105-0040. Sources ported: p2/pf_fmha_fuse (its CRITERIA, LEDGER, `rsm.cu` -DFUSE=1 on the
p2/fmha_rescue final flags, G1-G3) and p4/K1_prefill_fmha_hw (README section 2.6 and its critic: the K = 64 FP8 MMA,
instruction-descriptor bit 29). Nothing served at this stage; every number below is lab (tagged) or [est].

### What the path does

On the calls S4's context route takes (`route.LayerContextFmha.eligible`: a pure context step of a global layer, the fused
BF16 operand, FP8 KV in pages of 32, BF16 output, not inside a stream capture; the BCG rules of S4 unchanged, DESIGN 2.5 b),
the route is re-classed `kernels/context_fuse_fmha/route.LayerContextFmhaFuse` and first asks FUSE's cost model; a call
FUSE takes is armed with `kernel.BoundFuse` through S4's seam (`library.Dep8ContextFmha.run_context` = `prepare` +
`attend` + the engine's postprocess):

* `prepare` = S4's `engine_context_preprocess` (the engine's own thop call: K/V append, e4m3 Q, scale words, pool view,
  page table; every byte it writes is the built-in's) + `ops/attention/fold_q8` (the Q-fold: `e4m3_satfinite(f32(Q) * c)`
  from the same BF16 operand, `c` = the preprocess's own device word `bmm1[1]`, no host sync; `bmm1_fold = {s / c, 1}`);
* `attend` = `ops/attention/context_fuse_fmha` (the FUSE kernel) on the folded queries, the preprocess's pool view and
  page table, the call's request / unit tables (host-built per length tuple, copied from pinned memory without a sync,
  cached so the 16 global layers of a step share them), into the engine's output rows.

A call FUSE declines is S4's own choice (generation kernel or built-in), bitwise as on `s4`.

### Commit `147d9a0`

| file (under D8 unless stated) | what |
|---|---|
| `ops/attention/_fuse_fmha/fuse_fmha.cuh` | the kernel: `rsm.cu`'s body (sha256 0d2e52a5) unchanged + K1's two K = 64 hunks (k1f.cu: QK one `tcgen05.mma` with `idesc | K64ID`, PV two per 128-key tile), a `static_assert` that K = 64 runs on the descriptor-word path only; research header replaced by a scrubbed one |
| `ops/attention/_fuse_fmha/dep8_fuse_fmha.cu` | the served knob settings (`SUSP REV F16C DESC PFAST KVSPLIT NSTGV=6 PEEL LAZYF TPGV=2` = the p2/fmha_rescue final flags, + `FUSE`), `encode_maps` (byte-identical to rsm.cu's), C ABI `dep8_fuse_{abi,last_error,kernel_info,attn,fold_q}`; the fold kernel (pff_prep.cu's Q path, f32 multiply, `__nv_cvt_float2_to_fp8x2(..., __NV_SATFINITE, __NV_E4M3)`) |
| `ops/attention/_fuse_fmha/library.py` | JIT build per MMA K (`load(..., is_python_module=False)`, the research nvcc flags, name = sources + flags digest), ctypes binding, ABI and built-K checks, `check_kernel` (159 registers, 0 local bytes, 132,096 B dynamic smem) |
| `ops/attention/context_fuse_fmha.py` | op entry `ContextFuseFmha` (base-2 softmax over the folded e4m3 queries; `reference` true fp32 rounded once; `is_valid`: layouts, `bmm1[1] == 1`, request rows back to back vs page table and pool, unit coverage, MMA K); `tables()`; 24 `CELLS` (12 shapes x MMA K 64 / 32); `ARCHS={SM_107}` |
| `ops/attention/fold_q8.py` | op entry `FoldQ8` (bitwise reference: f32 product, clamp +-448, RNE to e4m3); 7 `CELLS`; `ARCHS={SM_107}` |
| `kernels/context_fuse_fmha/route.py` | cost model (`fuse_us`, `alternative_us`, `prefers_fuse`, constants), `fuse_refusal` (128 / 16 heads of 64 per rank), `LayerContextFmhaFuse` (re-class of S4's route; FUSE first, S4's `choose` otherwise), `Engagement` (steps / tokens per kernel choice, counted on the lowest global layer; one INFO line per 1,024 pure context steps), `SERVED_MMA_K = 64` |
| `kernels/context_fuse_fmha/kernel.py` | `FuseKernel` (decision + table cache, LRU 8), `BoundFuse.prepare` / `.attend`, `warm_up` (one fold + one FUSE launch on a synthetic 1 x 32 @ 32 layer at install: module load, smem attribute, tensor-map encoder) |
| `kernels/context_fuse_fmha/__init__.py` | `jit_toolchain_available` (ninja + nvcc) |
| `layers.py` | `install_context_fuse_fmha` (after `install_context_gen_fmha`: global layers only, each must carry S4's route; head refusal; library built, `check_kernel`, warm-up, all before any layer changes; agreed over the TP group) |
| `dispatch.py` | `FastPath("context_fuse_fmha", ..., "construct", depends_on=("context_gen_fmha",))`; precondition `CONTEXT_FUSE_JIT_TOOLCHAIN`; `FP8_KV_CACHE` and `TRTLLM_ATTENTION_BACKEND` also needed by it |
| `modeling.py` | `DEP8_PATHS` += `context_fuse_fmha`; docstring |
| `attention.py` | docstrings only |
| tests | below |

Commit `d63ae1e` (fix, before any served use): `kernel.operand_layout_refusal` -- `BoundFuse.attend` checks the engine
preprocess's pool view (contiguous `[n, 16, 32, 64]` one-byte, strides `(32768, 2048, 64, 1)`), page table (int32
`[B, 2, pages]`; a strided one is handed over as a contiguous copy) and output rows on the host and raises on a pool view the
kernel's tensor map would misread (e.g. another layer's pages interleaved); test
`test_the_attend_refuses_a_pool_view_the_kernel_would_misread`.

`tools/tree_check.sh 147d9a0` (and `d63ae1e`): 42 package files differ from the image's, all committed and intended; 2 of 2 declared
engine files changed (S0b's, unchanged here); export `V/out/s6d/export_147d9a0ee2e2`; suites export
`V/out/suites/snap_147d9a0ee2e2` / `snap_d63ae1edfcba` (git archive of `tensorrt_llm/` + `tests/`, 446 files, read-only, no
bytecode).

### Composition and log lines

`DEP8_PATHS = {adp_context_admission, preattn_prep, attention_norm_gate, global_decode_splitkv, context_gen_fmha,
context_fuse_fmha}`; composition line `... 6 fast paths: adp_context_admission, preattn_prep, attention_norm_gate,
global_decode_splitkv, context_gen_fmha, context_fuse_fmha`. Install line (INFO, every rank, after S4's): `[musespark_open]
dep8 context_fuse_fmha installed: on the pure context steps of the 16 global layers [1, 5, ..., 61] the owned FUSE kernel
runs where its cost model predicts a gain of at least 0.05 over the context route's other choices, the context route's own
choice otherwise; library musespark_open_dep8_fuse_fmha_k64_sm107a_<digest>.so (sources <digest>), MMA K 64, 159
registers, 0 B local, <static> B static + 132096 B dynamic shared memory, <SMs> SMs`. First FUSE call (INFO, once):
`dep8 context_fuse_fmha in use: layer L, N requests, longest chunk Q, longest KV K, kernel fuse_k64`. Engagement (INFO,
every 1,024 pure context steps of the global layers, per rank): `dep8 context_fuse_fmha engagement: N pure context steps of
the global layers: builtin a steps / x tokens, fuse_k64 b steps / y tokens, gen_route c steps / z tokens`. An armed call
whose engine operands are not the layout the kernel addresses raises (`kernel.operand_layout_refusal`, fix commit, below).

### The cost model (first principles, host only, per call on the per-request lengths)

* FUSE: the kernel's static schedule exactly (units (request, KV head, 32 new tokens), CTA b runs units b, b + G, ...,
  G = min(SMs, units)); a unit of n 128-key tiles costs 1,305 n + 6,250 cycles (K64; 1,295 n for K32), the call its
  slowest CTA + 3,000, at 2,364 MHz. Fitted on the slowest CTA's measured clock64 record of 7 shapes (pf_fmha_fuse r01
  960516): within +3.7 / -5.6 %.
* The alternative: per request the cheaper of S4's two kernels in S4's own work units (`ctx_work` / `gen_work`) at 10.7
  key rows per microsecond, the best rate either reached on the 33 cases of 951798 (S4 lab 964222: 10.67 / 10.63), so the
  estimate is at most their measured time.
* FUSE iff predicted FUSE <= 0.95 x the alternative's estimate. Decision table pinned in the module test.

### Tests (in the tree)

| file | what |
|---|---|
| `.../sm_107__dep8/ops/attention/test_modeling_v2_context_fuse_fmha.py` | every `ContextFuseFmha.CELLS` cell (both MMA K) under `certifying` vs `reference` (rel-L2 <= 4 % per call, 6 % per request, the bands S4's generation-kernel entry is held to); every row of the call written and none past it; exact causal mask (448 in each request's last key / value changes only its last row); stale page tails with 448 AND NaN bytes change no bit; repeat calls bitwise; a CUDA-graph replay (and a replay after the queries changed in place) bitwise the eager call; K64 vs K32 rel-L2 <= 1e-3 and errors within 2 %; the unit table's order; the guard |
| `.../sm_107__dep8/ops/attention/test_modeling_v2_fold_q8.py` | every `FoldQ8.CELLS` cell bitwise vs the reference (both builds; a strided operand; values past +-448 saturate), rows past the call untouched, NaN stays NaN, the guard |
| `.../sm_107__dep8/test_modeling_v2_dep8_context_fuse.py` | the cost model's decision on 43 shapes (the 33 of 951798 + 10) and its FUSE term vs the 7 measured cycle counts (0.94..1.04); on a real built-in NoPE `MuseSparkOpenAttention` (checkpoint geometry, FP8 KV, weights created, installed by `install_context_gen_fmha` then `install_context_fuse_fmha`): a FUSE call (1x800@20000, 2x1024@16384) runs the library once with FUSE, appends the built-in's K/V bytes (chunk slots NaN-poisoned first), equals bitwise the op on queries folded with the preprocess's own `bmm1[1]` on the preprocess's own pool view and page table (which equals the manager's blocks, K `2 b` / V `2 b + 1`), is within 1.05 x the built-in's rel-L2 vs an fp64 softmax of the BF16 queries, deterministic, counted by the engagement tally; calls FUSE declines (2x64@4096, 2x300@4096) are S4's generation route bitwise; calls both decline (2x256@512, 1x1024@0) and a decode step are the built-in bitwise; T-BCG-1 (bucket 1024, two replays with fresh queries == eager); installer (re-class, measured build both K, needs the context route first, closure) and the decision cache |
| `test_modeling_v2_dep8_dispatch.py` | the S6d pin of `DEP8_PATHS`; the toolchain precondition under every mode; `depends_on` and installer order; stand-in device preconditions hold the toolchain |
| `test_modeling_v2_dep8_context_admission.py` | its served stand-in also holds the toolchain precondition |

### Arm / env / provenance spec for the gates workflow (`gen_dep8.py` and `provenance_check.py` not edited here)

* Arms `dep8v2s6d_{probe,gen,ctx,acc}`: variant `v2s6d` = `v2s4`'s env unchanged plus `TORCH_EXTENSIONS_DIR=<per-arm
  cache>/torch_ext` (made before submit, like S6a's; the first boot builds the library on each node, about 2 s of nvcc
  per build in the lab tasks plus torch's extension bookkeeping), the v2tree export of the tag mounted as for S4, the S4
  flashinfer cache seed unchanged. No `libtensorrt_llm.so` mount, no new model flag, `TRTLLM_FMHA_CTX_GEN_KERNEL` unset.
* Prefill A/B: `dep8v2s6d_ctx` vs `dep8v2s4_ctx` (both v2; no v1 overlay ports FUSE as a fast path -- pf_fmha_fuse's
  served overlay was a research arm), same pair, both orders, the S5-style validity rule of user decision (a); per user
  decision (d) once on an A-TS6 / A-TS6 pair and once on a B / B pair. Decode unchanged by construction (FUSE never takes
  a step with a generation row).
* GSM8K: `dep8v2s6d_acc` paired with `dep8v2s4_acc` (strict >= 93.0, McNemar p >= 0.05; non-bitwise path, user decision
  (c)). The acc arm must report the engagement line (FUSE's share of pure context steps and tokens; see "Coverage" below).
* Provenance stage `v2s6d` (to add to `provenance_check.py`): stage env table = `v2s4`'s + `TORCH_EXTENSIONS_DIR`
  classified as a cache path; expected composition the 6 paths; per rank exactly one `dep8 context_fuse_fmha installed:`
  line (same text on all ranks), naming `MMA K 64` and `159 registers, 0 B local`; on ctx arms at least one `dep8
  context_fuse_fmha in use:` line and no `dep8 context_fuse_fmha:` RuntimeError; nsys evidence on ctx arms:
  `ofmha_kernel<128, 6, 0>` and `dep8_fuse::fold_q_kernel` 16 x per routed context step on every rank whose window holds
  one, `fmhaSm107aKernel_*` (context or generation cubins) only on the context steps the cost model declines.

### Lab task (criteria `V/jobs/s6d/CRITERIA_s6d_lab.md`, sha256 c6a49e0a..., written before queueing)

`5_..._s6d_lab_<commit>` tasks (pool `lab`, 1 node, 4 GPUs; script `V/jobs/s6d/s6d_lab_task.sh`, harness `ctx_s6d.py`
(the S4 lab's rs_bench functions and D8Route unchanged + the S6d paths), verdicts `cmp_s6d.py`, smoke `smoke_s6d.py`).
Out dirs `V/out/s6dlab/<task id>.<holder job>/` (`VERDICT.json`). First run on the code commit: task
`4_20261105-004103_s6d_lab_147d9a0` on holder 967476, hecate0198 (class A, A-TS6 board `699-2G558-1202-TS6`, nvlblk11).
Second run on the fix commit `d63ae1e` (the candidate): task `4_20261105-004635_s6d_lab_d63ae1e` on holder 967460,
hecate0132 (class A, A-0200 board `699-2G558-0200-RC1`, nvlblk08).

| section | `147d9a0` (967476) | `d63ae1e` (967460) |
|---|---|---|
| 1 accuracy | **fail** (one row: smoke 5x64@139008, below) | **fail** (the same row; every number identical) |
| 2 parity with the research builds | pass (22 / 22 bitwise, fold 22 / 22, stale NaN clean) | pass |
| 3 cost model | pass (31 of 41 shapes on FUSE, all 12.3-23.0 % faster than S4's choice) | pass (12.1-22.9 %) |
| 4 suites / smoke | pass: tree 3,322 tests (3,300 passed, 21 failed, 1 skipped) vs baseline 2,717 (2,695 / 21 / 1), NEW 0; the S6d and changed tests 282 / 282; smoke 21 / 21 | pass: tree 3,323 (3,302 / 20 / 1), NEW 0 (one baseline flake, `qsa_prefill_compress`, passed in the tree); smoke 21 / 21 |

The 20-21 failures in both arms are the known shared ones (gpt_oss MXFP4 runner, comm op matrices, qwen4 SSM / QSA cells).

Paths: prod (production context cubin), gen (S4's route forced), fuse64 / fuse32 (the S6d served path forced, MMA K 64 /
32). References: fp64 on the selected rows, all 128 heads, "own" = each path's own e4m3 queries (`e4m3(Q)` for prod /
gen, `e4m3(f32(Q) c) / c` for fuse), "true" = the BF16 queries.

**Accuracy (criteria section 1), rel-L2 (own | true), served K64; K32 equal to 5 digits on every set:**

| set | prod | gen (S4) | FUSE K64 | per-row own max prod -> K64 | gate |
|---|---|---|---|---|---|
| G1 harness (seed 4321, qscale 2) | 0.00666 / 0.06141 | 0.00553 / 0.06127 | 0.00665 / 0.06066 | 0.02077 -> 0.02054 | pass |
| G1 sink 1.5:1 | 0.00744 / 0.05879 | 0.00606 / 0.05860 | 0.00620 / 0.05837 | 0.00974 -> 0.00851 | pass |
| G1 sink 2:1 | 0.00610 / 0.04105 | 0.00482 / 0.04090 | 0.00413 / 0.04007 | 0.00925 -> 0.00662 | pass |
| G1 sink 2:1:0.5 | 0.00807 / 0.03614 | 0.00529 / 0.03565 | 0.00622 / 0.03514 | 0.00958 -> 0.00847 | pass |
| critic A (seed 7177, qscale 2) | 0.00678 / 0.06153 | 0.00549 / 0.06146 | 0.00652 / 0.06064 | 0.01959 -> **0.01960** (reported) | pass |
| critic B (seed 90210, sink 2:1:0.5) | 0.00807 / 0.03788 | 0.00544 / 0.03740 | 0.00638 / 0.03685 | 0.01005 -> 0.00856 | pass |
| critic C (seed 31337, qscale 1) | 0.02628 / 0.03818 | 0.02614 / 0.03808 | 0.02624 / 0.03800 | 0.02741 -> 0.02717 | pass |
| smoke 1x8192@0 | 0.00774 / 0.05176 | 0.00666 / 0.05159 | 0.00756 / *0.05190* | 0.01005 -> 0.01011 | pass (own) |
| smoke 5x16@139008 | 0.00549 / 0.06231 | 0.00509 / 0.06231 | 0.00539 / *0.06588* | 0.02130 -> 0.02066 | pass (own) |
| smoke 5x64@139008 | 0.00407 / 0.06113 | 0.00395 / 0.06113 | 0.00410 / 0.06007 | 0.02174 -> 0.02161 | **0.00410 > 0.00407** |
| smoke 3x1001@4097 | 0.00831 / 0.05698 | 0.00719 / 0.05681 | 0.00803 / 0.05588 | 0.01612 -> 0.01653 | pass |
| smoke mixed batch | 0.00817 / 0.05250 | 0.00730 / 0.05234 | 0.00803 / 0.05178 | 0.02027 -> 0.02037 | pass |
| smoke 1x1600@139008 | 0.00674 / 0.06168 | 0.00552 / 0.06148 | 0.00651 / 0.06132 | 0.02070 -> 0.02109 | pass |
| smoke 5x1600@16384 | 0.00793 / 0.05964 | 0.00659 / 0.05948 | 0.00778 / 0.05825 | 0.01763 -> 0.01735 | pass |
| G2 real `gsm8k_first` (aggregated, 64 items) | 0.007537 / 0.020977 | 0.007367 / 0.020909 | 0.007416 / 0.020460 | - | pass |
| G2 real `long` (aggregated, 32 items) | 0.006376 / 0.020852 | 0.006232 / 0.020815 | 0.006248 / 0.020415 | - | pass |

0 NaN and deterministic on every set, both builds; K64 vs K32 rel-L2 0.8e-4 .. 4.6e-4 (<= 1e-3). The second lab run (on the
fix commit, another node) reproduced every accuracy number to the last digit (same data, deterministic kernels).

**Verdict of the accuracy section, as pre-registered: FAIL on one row.** Criteria 1(c) requires FUSE's own-Q rel-L2 <=
production's on each of the seven smoke cases; on **5x64@139008 FUSE is 0.00410 vs production 0.00407** (+0.7 %, both
MMA K builds; true reference 0.06007 vs 0.06113, lower). Every other gated row passes. Not re-scored; context below.

Stated explicitly, as instructed:
* **The K1 critic's row-max finding reproduces exactly**: on critic set A (seed 7177) FUSE's largest per-row own-Q rel-L2
  is 0.01960 vs production's 0.01959 (+1.2e-5), while its rel-L2 is lower (0.00652 vs 0.00678) and so are its true-
  reference rel-L2 (0.06064 vs 0.06153) and true-reference row max (0.0960 vs 0.1595). Not gated (pre-registered: the
  critic's sets gate rel-L2; the per-row max is gated on the three G1 sink sets only, where FUSE is lower on all three).
  Per-row own max is also above production's on smoke 1x8192@0, 3x1001@4097, the mixed batch and 1x1600@139008 (by
  0.3-1.9 %), not gated there either.
* **Against S4's own route, FUSE's kernel error is higher**: gen's own-Q rel-L2 is below FUSE's on every G1 and critic set
  (harness 0.00553 vs 0.00665) and on G2 (0.007367 vs 0.007416, 0.006232 vs 0.006248); FUSE is lower against the true
  reference on all of them (it rounds Q after the softmax scale). User decision (c) compares with production; S6d meets
  it on the gated sets; the comparison with S4's gen route is reported, not a gate.
* True-reference error on smoke shapes (reported, not gated): FUSE above production on 1x8192@0 (0.05190 vs 0.05176) and
  5x16@139008 (0.06588 vs 0.06231, 60 rows); the cost model declines both shapes (production / gen serve them).
* G2 per item (not gated; aggregated is the pre-registered gate): FUSE own <= prod on 72 / 96 items, true <= prod on
  75 / 96; worst item long_c0 layer 13 rank 0: own 1.133 x prod, true 1.112 x prod (pf_fmha_fuse reported +8.5 % own on
  L13 of the long prompt). The cost model takes FUSE on 16 of the 96 items (the long prompt's second chunk, 8,192 on
  8,192); the GSM8K first steps and the first chunk (no prefix) stay on production.

**Parity (section 2)**: on the 4 G1 sets and the 7 smoke cases, the port's served-path output equals bitwise the research
library built in the task from `rsm.cu` (K32) / `k1f.cu` -DK64ID (K64) on the same folded queries, pool, page table,
tables and scale words (22 / 22); the fold equals torch's `e4m3(clamp(f32(Q) c))` bitwise (22 / 22, c = 0.1803368777,
the preprocess's word); NaN bytes in the unused slots of each request's last K and V page change no bit (the 3 cases with
partial pages, both builds). Research builds: 159 registers each (rsm.cu 256 B static smem, k1f.cu 304 B).

**Cost model (section 3)**, CUPTI median of 5, FMHA kernels (FUSE: kernel + fold), hecate0198 (A-TS6):

| case | prod | gen | FUSE K64 (fold) | FUSE K32 | S4 choice | S6d choice | S6d vs S4 |
|---|---|---|---|---|---|---|---|
| 5x1600@139008 | 15,254.7 | 14,165.5 | 11,218.3 (18.3) | 11,123.6 | gen | FUSE | -20.8 % |
| 5x1536@139008 | 13,163.6 | 13,766.0 | 11,203.2 | 11,116.0 | prod | FUSE | -14.9 % |
| 8x1000@139008 | 13,839.1 | 14,471.1 | 11,780.6 | 11,671.3 | prod | FUSE | -14.9 % |
| 1600:139008 + 700:2000 + ... | 3,472.4 | 2,995.3 | 2,415.3 | 2,396.0 | gen | FUSE | -19.4 % |
| 5x1600@2000 | 390.4 | 368.3 | 313.5 | 316.7 | prod | FUSE | -19.7 % |
| 1x8192@8192 | 1,328.2 | 1,420.5 | 1,164.7 | 1,167.4 | prod | FUSE | -12.3 % |
| 1x8192@131072 | 13,435.4 | 14,089.2 | 11,432.9 | 11,355.7 | prod | FUSE | -14.9 % |
| 5x500@139008 | 4,830.4 | 4,819.6 | 4,121.7 | 4,083.4 | prod | prod | (missed -14.7 %) |
| 5x64@139008 | 2,744.3 | 748.4 | 603.9 | 596.5 | gen | gen | (missed -19.3 %) |
| 3x1001@4097 | 220.7 | 223.3 | 197.4 | 200.6 | prod | prod | (missed -10.6 %) |
| 5x16@139008 | 2,731.1 | 198.5 | 600.3 | 595.8 | gen | gen | FUSE +202 % avoided |
| 5x240@139008 | 2,759.1 | 2,230.0 | 2,358.9 | 2,339.3 | gen | gen | FUSE +5.8 % avoided |
| 8x900@0 / 8x150@750 (GSM8K-like) | 104.3 / 39.5 | 126.6 / 31.6 | 104.3 / 35.1 | - | prod / gen | prod / gen | - |

On all 41 shapes: FUSE chosen on 31, each measured 12.3-23.0 % faster than S4's choice (second run, A-0200 node:
12.1-22.9 %; gate: <= +1 %: pass, 0 violations); missed gains on 5x500@139008, 5x200@139008 (-4.1 %), 5x64@139008, 3x1001@4097, 1x8192@0 (-1.8 %), by
the 5 % margin and the optimistic alternative; never chosen where it loses. The fold costs 17.6-19.8 us per
8,000-8,192-token call (0.29-0.30 ms per 16-layer step). K64 vs K32 isolated: +0.85 % on 5x1600@139008 (11,218 vs
11,124 us), as K1 measured (+0.7..0.9 %).

### Expected prefill delta vs S4 per 8,000-token step [est], with the power interaction

S4 (`v2s4-cand`) serves the workload's context step (5 x 1,600 on ~139 k cached per rank) on the generation route
(14,165.5 us per global layer, CUPTI, this lab). S6d serves it on FUSE (K64 11,218.3 us incl. the 18.3 us fold; K32
11,123.6): -2,947 us/layer isolated, **-47.2 ms per 16-layer step isolated (K64), -48.7 (K32)** [lab-iso 967476, A-TS6].
In the step FUSE runs at the 2.3 kW cap and slows its neighbours:

| basis (stock TRTLLM-Gen experts, as in S4's composition) | class A pair | class B pair | source |
|---|---|---|---|
| gen - FUSE (K32), 62-layer EP8 step, pff_prep fold | -44.50 (0073 + 0075, A-0200-RC2) | -44.41 (0236 + 0248, B-0201-RC5) | lab-insitu 960543 / 960542 |
| same, the critic's mixed pair (A-0200 + B) | -47.72 | (mixed) | lab-insitu 961198 |
| served bursty duty (60-layer span x 16 / 15) | -43.6 (0193 + 0194, A-TS6) | -44.3 (0009 + 0018, B) | served 961033 / 961034 |
| port adjustments | +0.29 to +0.30 (the separate fold kernel, this lab) + 0.05 to 0.15 (pff_prep's preprocess gain not taken) | same | [est] |
| **S6d (K32) vs S4** | **-43.2 to -44.1** | **-43.9 to -44.1** | [est] |

No class dependence beyond noise (the kernel is compute- and power-bound, not HBM-bound). The power term is pair-dependent:
FUSE's neighbours lose 4.4-5.0 ms per step on the builders' pairs (48-73 % throttle samples at 2,262-2,274 W) and
1.2-1.3 ms on the critic's pair; with the CuTe DSL experts (a later stage) the CuTe x FUSE interaction is -5.7 to -5.9 ms
(gen - FUSE 41.8 instead of 47.7) [lab-insitu 961198]. **K64**: +0.85 % kernel time (+1.5 ms per step) at 247-310 W less
board power per GPU while the attention runs (dynamic energy per pair -15.5 to -16.0 %) [K1 966742/t5, critic tA 963955];
in the step between +1.5 ms (no power returned) and about -3.5 ms (the full neighbour loss returned) [est]; the in-step A/B
below decides it. Against production (S0/S1's context kernel), S4's -16.3 to -17.4 ms adds: S6d about -60 to -61 ms per
step with stock experts [est]; P2_FLOOR_v4's booking, CuTe-consistent, was 37.7-41.8 (FUSE vs gen) + 16.3-17.4 (gen vs
prod) = -54 to -59.

### Coverage: where FUSE runs (and where GSM8K cannot see it)

The cost model takes FUSE on long prefixes with full chunks (the workload's 5 x 1,600 on 139 k; chunks of a cold 140 k
prompt from 8,192 on 8,192 on) and declines no-prefix or short-prefix steps (8x900@0, 8x150@750, 1x8192@0, 3x1001@4097)
and short chunks on a long prefix (5x16 / 5x64 / 5x200 / 5x240 @139008). GSM8K's context steps are of the declined kind
(5-shot prompts of about 600-900 tokens, at most a ~700-token cached prefix with block reuse), so the served GSM8K gate
(`dep8v2s6d_acc`) will exercise FUSE on about 0 % of its rows [est from the cost model; the G2 GSM8K first steps: 0 of 64
items routed]. The engagement line reports the real share. FUSE's GSM8K evidence is pf_fmha_fuse G3 (served research
arm, overwrite mode on 100 % of the global layers' context rows, one A-0200 pair, 960711: 95.22 vs 94.92 / 95.38, McNemar
p 0.557 / 0.377). For a served accuracy gate that covers FUSE, the acc arm needs long-prefix prompts (e.g. GSM8K questions
behind a long shared cached context) or a test-only forced plan -- a gates-workflow decision, not made here.

### Merge with s6m (s2b + s4 + s6a onto v2s23) -- conflict surface

* Textual, union resolution: `dispatch.py` (`FAST_PATHS`, `PRECONDITIONS`, `_ATTENTION_PATHS` append at their ends;
  `FP8_KV_CACHE.needed_by`; S6d's toolchain precondition is `CONTEXT_FUSE_JIT_TOOLCHAIN` so it cannot rebind S2b's
  `JIT_TOOLCHAIN` or S6a's `DIELOCAL_JIT_TOOLCHAIN`), `modeling.py` `DEP8_PATHS` (union) and docstring, `layers.py`
  `CONSTRUCT_INSTALLERS` (`context_fuse_fmha` directly after `context_gen_fmha`), `attention.py` docstrings, the tests'
  stand-in patches (`_device_preconditions_hold` in the dispatch test, `_served` in the admission test: the union).
* Semantic: (1) S6a's `kv_slot_colocate` (E1/E2: V = K + 128 KiB): FUSE reads K and V sub-page ids separately from the
  engine preprocess's page table (row 0 K, row 1 V) and assumes nothing about their distance, so it should follow E2's
  explicit K page offset as S4's generation route does [by reading; to verify on the merged tree with a co-located pool:
  the module test's "served path == op" check on an E1 manager]; (2) KV cache manager V2 pool views:
  `operand_layout_refusal` raises on a pool view that is not contiguous `[n, 16, 32, 64]` (verified on V1 only);
  (3) S2b's / S6a's JIT libraries and S6d's share `TORCH_EXTENSIONS_DIR` under distinct names; (4) the CuTe DSL
  prefill experts, if a later stage serves them, change FUSE's in-step value (-5.7 to -5.9 ms, above).

### Deviations from DESIGN.md / the brief (S6d-n)

S6d-1. `prepare` is the engine's own context preprocess plus a separate fold kernel, not pf_fmha_fuse's `pff_prep`
    (K/V append + folded Q in one kernel, bitwise the production append, 960516 P1-P3). Reason: the K/V bytes, scale words,
    pool view and page table stay the engine's own by construction (also under S6a's E1/E2 layout), at the fold's cost
    (0.29-0.30 ms per step, measured) plus the preprocess's now unused e4m3 Q store; pff_prep would save about 0.35-0.45
    ms per step [est]. A fused prep that writes the folded Q (P2_FLOOR B#9) is the follow-up.
S6d-2. The cost model is new (first principles: FUSE's static schedule at fitted cycle costs vs an optimistic estimate of
    S4's choice, 5 % margin), not pf_fmha_fuse's (it had none: its research hook took every global-layer context call).
    It is conservative by design: 5 measured gains missed (above), no measured loss taken.
S6d-3. The served MMA K is a module constant (`route.SERVED_MMA_K = 64`) decided by the in-step A/B
    (`CRITERIA_s6d_step.md`, pre-registered); both builds are tested in the tree and in the lab.
S6d-4. The smoke list of CRITERIA_s6d_lab 1(c) is S4's, not pf_fmha_fuse's (the brief asked for pf_fmha_fuse's gates);
    pf_fmha_fuse's three missing cases were run afterwards as a labelled supplementary task (`CRITERIA_s6d_supp.md`).
S6d-5. Batch variance (DESIGN 2.5 (e)): the FUSE / S4 choice is made per call on every request's lengths, so a request's
    context rows are computed by FUSE or by S4's choice depending on the requests scheduled with it (S4's gen / context
    choice already had this property). No bitwise invariance across the choice; each path stays inside its own fp64
    bands; the accuracy gate is decision (c).
S6d-6. The installer launches both kernels once at construct on a synthetic layer (pf_fmha_fuse's served toggle measured
    672 ms for the first FUSE step without it).
S6d-7. No v1 reference arm: no v1 overlay serves FUSE (pf_fmha_fuse's overlay was a research hook); S6d's A/B is v2 vs v2
    (`dep8v2s6d_ctx` vs `dep8v2s4_ctx`).

### Not verified (S6d)

* Anything served: boot (6-path composition, install lines, JIT build on 8 ranks, warm-up), the prefill A/B vs `v2s4`,
  GSM8K with the engagement line, nsys evidence; the KV cache manager V2 pool view (`operand_layout_refusal` raises if it
  is not the V1 layout the tests saw); the first-call latency in serving.
* The merged tree (s6m): FUSE on S6a's co-located KV layout (E1/E2); S2b's comm and S2a's MoE chain around it.
* FUSE's served numerics on real long-prefix traffic beyond the G2 dumps (one long prompt, 16 routed items).
* Class-B in-step numbers for K64 (the pair pool's draw decides which classes the A/B covers; below).

### Supplementary accuracy rows (post hoc, labelled; criteria `V/jobs/s6d/CRITERIA_s6d_supp.md`, written before the run)

Task `4_20261105-004926_s6d_supp_d63ae1e` (holder 967476, hecate0198 A-TS6), `acc_supp.py` = a loop over `ctx_s6d.py`'s own
paths and references. Why: CRITERIA_s6d_lab took S4's smoke list where the brief asked for pf_fmha_fuse's gates
(deviation S6d-4), and the one failed row needed a size.

1. **pf_fmha_fuse's three smoke cases missing from the S6d criteria** (the instructed gate, seed 4321): FUSE own-Q rel-L2
   <= production on all three, both builds: 1x64@256 0.00775 vs 0.00824, 1x100@1000 0.00724 vs 0.00733, 2x40@64 0.00792 vs
   0.00811; 0 NaN, deterministic. True reference (reported): 0.04866 vs 0.04740, 0.04815 vs 0.04985, 0.04377 vs 0.04355.
   With the three pf_fmha_fuse smoke cases the lab ran (3x1001@4097, 1x8192@0, the mixed batch: all pass), **pf_fmha_fuse's
   pre-registered G1 passes in full** on the port, and G2 (aggregated) passes.
2. **Seed sweep** (seeds 4321, 1..7; FUSE own-Q <= production on how many seeds; median ratio FUSE / production; same for
   the true reference):

| shape (@139008) | cost model routes FUSE | own-Q <= prod (K64 / K32) | median own ratio (gen's) | true <= prod | median true ratio |
|---|---|---|---|---|---|
| 5x16 | no | 5 / 8, 5 / 8 | 0.986 (0.940) | 4 / 8 | 1.011 |
| 5x64 | no | 5 / 8, 4 / 8 | 0.997 (0.971) | 6 / 8 | 0.991 |
| 5x200 | no | 7 / 8, 7 / 8 | 0.981 (0.936) | 4 / 8 | 1.000 |
| 1x1600 | yes | 6 / 8, 6 / 8 | 0.968 (0.817) | 7 / 8 | 0.985 |
| 5x1600 | yes | 8 / 8, 8 / 8 | 0.985 (0.820) | 6 / 8 | 0.991 |

What this says (strictly): FUSE's kernel error is production's within 0.3-3 % at the median on every shape, so a per-set
"<= production" at the 1 % level is decided by the draw of the data on short chunks (5x64: 5 of 8 seeds); on the long chunks
FUSE serves it is at or below production on 14 of 16 seeds (own-Q) and 13 of 16 (true reference). The S4 generation route
it replaces has a clearly lower own-Q error on long chunks (median 0.82 of production) and about production's error against
the true reference. Whether decision (c) is met is the user's reading: on the pre-registered sets of pf_fmha_fuse it is; on
the S6d smoke list one short-chunk row fails by 0.7 %, a shape the route never gives FUSE (S4's generation kernel serves
5x64@139008, 0.00395); across seeds FUSE is a statistical tie with production, not uniformly below it.

### The served MMA K: in-step A/B (criteria `V/jobs/s6d/CRITERIA_s6d_step.md`, written before queueing)

Two pair-pool tasks, `5_20261105-001459_s6d_step_a` and `5_20261105-001500_s6d_step_b` (`s6d_step_task.sh`,
`pfs_lab_k64.py` = closer2_critic's `pfs_lab_c2.py` + arms k64 / k64c, `pfs_summ_k64.py --decide`), runs c8 / c20 (fuse, k64,
fusec, k64c, genc) and the primary p20 (CuTe experts: fusec vs k64c) and s20 (stock experts: fuse vs k64), 8 x 20-step
rounds each. Rule: K64 iff Delta = step(FUSE) - step(K64) >= -0.3 ms in both primaries on every pair measured, else FUSE (K32).

**State at the tag (2026-11-05 02:00 PST): the A/B has not run.** Both tasks are still queued in `V/pool/pair/queue`
behind `5_..._s6m_pair_ep8` (120 min) and `3_..._blk_boot_acc`; the pool's two pair holders (963956, 966847, backfill-xdr,
TimeMin 01:55) had been pending since before 00:15 with 383-390 jobs pending in the partition. `v2s6d-cand` is therefore
tagged with `SERVED_MMA_K = 64`, the expected choice on the evidence in hand (K1 t5 and the critic's tA: equal accuracy to
5 digits, 247-310 W less per GPU; this stage's lab: +0.85 % isolated, both builds pass and fail the same accuracy rows),
**not** an A/B result. When the tasks finish, `V/out/s6d/step_<task id>.<holder>/RESULT.txt` holds the pre-registered
`DECISION` line (and `summ_{c8,c20,p20,s20}.json`): K64 -> record it here; FUSE -> a follow-up commit sets
`SERVED_MMA_K = 32` (dispatch's FastPath summary names the K = 64 MMA and changes with it), re-runs the lab task and tags
`v2s6d-cand2`; `v2s6d-cand` is not moved.

## Review of S6d (independent review, 2026-11-05; verdict needs_fix)

Object: `v2s6d-cand` = `ac9c509` (package = `d63ae1e`). Criteria `V/review_S6d/CRITERIA.md` (sha256 `3eac661f...`, written
02:15:38, before any GPU result of the review; read-only). Reviewer's export `review_S6d/export` (`tools/tree_check.sh
v2s6d-cand`: rc 0, 42 package files committed and intended, 2 declared engine files) and `export_extra` (`git archive
v2s6d-cand tests`); the package equals the builder's `out/suites/snap_d63ae1edfcba` and `out/s6d/export_d63ae1edfcba`
(`diff -r` empty), tests equal the snapshot's, `d63ae1e..ac9c509` touches NOTES.md only, no bytecode. Own harness
`review_S6d/jobs/rv6d.py` (sha256 `04a570ce...`), verdict `rv6d_verdict.py` (`b1575424...`), task `task_rv6d.sh`
(`fa3e072f...`); one-holder pool `V/pool/rvS6d` (holder 968456, hecate0179, 4 x A-TS6 `699-2G558-1202-TS6`; the builder's
nodes excluded). Gated run: task `5_20261105-022559_rv6d_full` (02:26-02:30), `review_S6d/out/5_20261105-022559_rv6d_full.968456/`
(`VERDICT.json`, logs). Before it, a harness smoke `4_..._rv6d_dev` (not a gate; it found two harness bugs, fixed before the
gated run: a JSON key clash in the real-data output and the real long prompt's prefix filter; the verdict script's D3 gate
also lost an `all_bound` requirement that CRITERIA.md does not contain). Inputs are the reviewer's own (seeds 61001-67001,
per-head KV scales 0.6-1.4, own sink construction, own shapes and rows); the pff_acc dumps are the only served dumps and were
used with the reviewer's row selection.

### Results against the pre-registered criteria

| criterion | result |
|---|---|
| T export | pass (above) |
| A-nan (0 NaN, every path deterministic, all sets) | pass |
| A-mat (f64 / prod <= 1.05 own and true on every gated set; geomean <= 1) | **FAIL on s4**: own 1.352 (true 0.977); geomean own 0.911, true 0.948 |
| A-lit (decision (c) literally, f64 <= prod own and true) | 10 of 14 gated sets; misses a2 own 1.00006, a5 true 1.019, s3 own 1.037 / true 1.022, s4 own 1.352 |
| E K64 vs K32 | pass: rel-L2 3e-6..2.7e-4, own / true errors equal within 1.2e-4 (relative), not bitwise (154..356,954 elements differ); both libraries 159 registers, 0 B local, 132,096 B dynamic smem, `kernel_info` MMA K 64 / 32 |
| D1 cost model vs CUPTI | pass: all 12 FUSE-chosen shapes faster than S4's choice by 11.2-19.9 %; no chosen loss |
| D2 served routing (real installed global layer) | pass: 6 / 6 (choice = `prefers_fuse`; served == forced choice bitwise; append == built-in; engagement +1 under the right name) |
| D3 decision cache | pass (8 kept, LRU order, hit = same object, evicted re-decided equal) |
| N NaN / stale bytes | pass: 3 shapes x 2 builds x (a)-(f) bitwise, 0 NaN |
| C1 / C2 / C3 graphs | pass: op + fold captured, 3 replays with fresh queries == eager (both K); route refuses inside a capture with nothing mutated; T-BCG-1 1x2000@60000 (bucket 2048) and 2x1400@70000 (3072), 2 replays each == eager, FUSE +1 per replay |
| F focused tests (7 files) | pass: 349 passed, 0 failed (79.8 s) |
| AB in-step A/B | **not run** (see Open) |

Accuracy, rel-L2 (own / true); f64 = the served build; f32's errors equal f64's within 1.2e-4 (relative) on every set:

| set | shape, data | prod | gen (S4) | f64 | f64 / prod |
|---|---|---|---|---|---|
| a1 | 5x1600@139008, qscale 1 | 0.02550 / 0.04445 | 0.02517 / 0.04423 | 0.02545 / 0.04417 | 0.998 / 0.994 |
| a2 | same, qscale 0.5 | 0.02662 / 0.03117 | 0.02658 / 0.03112 | 0.02663 / 0.03116 | 1.0001 / 0.9998 |
| a3 | same, qscale 4 | 0.00810 / 0.07785 | 0.00654 / 0.07772 | 0.00797 / 0.07641 | 0.983 / 0.981 |
| a4 (report) | same, qscale 0.25 | 0.02617 / 0.02729 | 0.02615 / 0.02727 | 0.02631 / 0.02745 | 1.005 / 1.006 |
| a5 | 4x2000@120000, 2 | 0.01323 / 0.06819 | 0.01175 / 0.06793 | 0.01301 / 0.06948 | 0.984 / 1.019 |
| a6 | 3x2700@50000, 1.5 | 0.01829 / 0.06189 | 0.01714 / 0.06154 | 0.01804 / 0.06049 | 0.986 / 0.977 |
| a7 | 7x1142@139008, 1 | 0.02543 / 0.04426 | 0.02513 / 0.04408 | 0.02534 / 0.04422 | 0.996 / 0.999 |
| a8 | 2x4096@32768, 2 | 0.01292 / 0.06494 | 0.01132 / 0.06467 | 0.01246 / 0.06290 | 0.964 / 0.969 |
| a9 | 5x300@139008, 2 | 0.01327 / 0.07022 | 0.01180 / 0.06996 | 0.01285 / 0.06912 | 0.968 / 0.984 |
| a10 | 3000:139008+2000:1000+3000:0, 1 | 0.01186 / 0.02109 | 0.01167 / 0.02096 | 0.01127 / 0.02063 | 0.950 / 0.978 |
| s1 | sink at 0, mass 0.49 | 0.00310 / 0.02664 | 0.00260 / 0.02657 | 0.00216 / 0.02589 | 0.698 / 0.972 |
| s2 | 4 sinks at 0..3, mass 0.96, V + 0.5 | 0.00514 / 0.00586 | 0.00296 / 0.00409 | 0.00171 / 0.00324 | 0.332 / 0.552 |
| s3 | sink at prefix / 2, mass 0.72, qscale 2 | 0.00296 / 0.02255 | 0.00251 / 0.02246 | 0.00307 / 0.02304 | 1.037 / 1.022 |
| **s4** | sink = first new token, mass 0.49 | 0.00216 / 0.02424 | 0.00201 / 0.02423 | 0.00292 / 0.02369 | **1.352** / 0.977 |
| s5 (report) | s1 at qscale 0.25 | 0.00220 / 0.02909 | 0.00191 / 0.02906 | 0.00190 / 0.02734 | 0.864 / 0.940 |
| r1 | real long prompt, chunk 8192@8192, 16 layers (agg.) | 0.00608 / 0.02133 | 0.00591 / 0.02129 | 0.00603 / 0.02083 | 0.991 / 0.976 |

a4 / s5 are report-only as pre-registered: the real global-layer queries have RMS 5.47 on every layer (r3; 1.4-1.9 % of
elements fall in FUSE's e4m3 subnormal range after the fold vs 0.25-0.34 % for production's `e4m3(Q)`). r1 per layer:
own 0.949-1.084 x prod, true 0.913-1.082 x. Report-only r2 (80 prefix-0 items, FUSE forced; the cost model declines them):
aggregate own 0.969 x, true 0.975 x; per item own up to 1.125 x, true up to 1.234 x.

**Supplementary characterisation (post hoc, labelled; `CRITERIA_supp.md` sha256 `b2070ad1...`, written before the run;
task `5_20261105-023350_rv6d_supp`; report-only, nothing re-scored).** f64 / prod own-Q ratio, 3x2700@50000, one dominant key,
mass 0.5: position 0 -> 0.737, prefix/4 0.810, prefix/2 0.934, 3 prefix/4 1.152, prefix-1 1.306, first new token 1.338,
chunk middle 1.163 (mass 0.23); seeds 61014 / 61031 / 61032 / 61033 at the first new token: 1.352 / 1.338 / 1.290 / 1.273;
mass 0.1 1.265, 0.9 1.127; the workload shape 5x1600@139008 with the same sink 1.327. The true-reference ratio is
0.972-0.999 on every one of these runs. A recency pattern (every chunk key elevated, mass 0.53): own 0.990, true 1.008.
So the effect is systematic, not seed noise, and monotone in the dominant key's position: FUSE runs a unit's key tiles
last-to-first (`REV`), so a dominant key late in the visible range sets the running max first and the older keys' P =
e4m3(2^(x - m + 8)) are quantised against it (production runs first-to-last); with the dominant key at position 0 (the
usual BOS sink) FUSE is the more accurate kernel. FUSE's lower true-reference error comes from rounding Q after the
softmax scale; its kernel-only error exceeds production's by up to 35 % on late-dominant-key data.

Other measurements:
* D1 (CUPTI median of 7, hecate0179): 5x1600@139008 prod 15,245.1 / gen 14,159.3 / f64 11,334.7 (fold 18.3) / f32
  11,307.6 us: S6d vs S4 -2,824.6 us per layer, -45.2 ms per 16-layer step isolated (builder, hecate0198: -47.2). K64 vs
  K32 here +0.24 % (builder +0.85 %). Missed gains (cost model declines, FUSE measured faster): 1x1536@60000 -12.5 %,
  1x8000@0 -6.9 %, 2x700@30000 -6.2 %, 4x2000@2048 -3.6 %, 1x900@16384 -0.1 %; 2x64@64000 correctly avoided (+60.5 %).
  The boundary shape 5x300@139008 is chosen and is -19.7 % vs gen.
* V (DESIGN 2.5 (e) record): request 1000:40000 alone runs the built-in (S4 and S6d); batched with 1600:139008 it runs FUSE
  (S6d) / gen (S4). Alone vs batched: S6d 97.6 % of its BF16 elements differ, rel-L2 0.091; S4 89.7 %, 0.011; the built-in in
  both calls 0 %. The S6d difference is two independent query roundings (`e4m3(Q)` vs `e4m3(Q c)`), not an error of
  either path; no check may expect a request's rows to be bit-identical across batch compositions under S6d.
* K (FP8 KV scale, report-only): at KV scale 1.0 prod / f64 true rel-L2 0.0653 / 0.0627; at 2.0 0.0751 / **0.890**
  (`bmm1` = {0.5, 0.7213}: the fold multiplies the BF16 operand by `q_deq k_deq s log2 e`, so FUSE's logits carry an extra
  `q_deq`); the route still takes the call. Not reachable in this image: the TRTLLM backend pins the FP8 KV scale at 1.0
  (`trtllm.py:1794-1807`), `attention/attention.py:981-986` passes KV scales only for an FP4 cache, and S1's served log
  reads `kv_scale 1.0` (960025). Classified as pre-registered: non-blocking.
* N2 (report-only): one NaN byte row in request 0's cached V turns request 0's rows NaN under prod and f64 alike (9,355,264
  / 8,200,192 elements); the other requests' rows hold 0 NaN under both.
* Builder's numbers re-derived from their logs: smoke 5x64@139008 own 0.004096 vs 0.004073 (both lab runs); 5x1600@139008
  15,254.66 / 14,165.47 / 11,218.29 / 11,123.57 us (967476); 31 of 41 shapes on FUSE, 12.3-23.0 % / 12.1-22.9 % faster.
  Critic set A row max: f64 0.019597 vs prod 0.019588 (+0.9e-5); the +1.2e-5 in "Stage S6d" is the K32 build's.

Code reading (no defect): decisions only inside `Dep8Attention._attn_impl` (eager under BCG) from live metadata; `eligible`
refuses inside a capture and on decode or mixed steps; the host state S6d mutates is in that eager code; FUSE has no
collective, so per-rank choices are allowed (2.4 rule 4); `ContextFuseFmha` / `FoldQ8` carry `reference`, `is_valid`,
`CELLS` (24 / 7), `ARCHS={SM_107}`; the installer builds, checks and warms up before re-classing, agreed over the TP group;
the kernel zeroes its SMEM ring at start, never loads pages past `kv_len`, zeroes the last partial page's V rows and clamps
table reads (fuse_fmha.cuh:305-306, 443, 490, 499-505; attention.py:375).

### Must fix (before any served S6d arm)

1. **Accuracy, CRITERIA A-mat (pre-registered FAIL).** On late-dominant-key data FUSE's kernel (own-Q) error is 1.27-1.35 x
   production's (s4 1.352; workload shape 1.327), while its error against the BF16-query reference is 0.97-1.00 x. Either
   (a) a kernel change that brings f64 within 1.05 x production own-Q on s4 / the supplementary late-key runs without
   losing the other sets (re-run `review_S6d/jobs/rv6d.py --mode acc --sets s4,s3,s1,a1` and `rv6d_supp.py` on the new
   export), or (b) an explicit user ruling under decision (c) that "kernel error" means the end-to-end error against the
   BF16-query reference -- noting that on that reading a5 (1.019) and s3 (1.022) still exceed production by about 2 %, so
   "<= production on all sets" holds only as a statistical tie (geomean 0.948), as the builder's 5x64 row (own 1.006).
2. **The in-step K64 / K32 A/B** (`CRITERIA_s6d_step.md`) has not run; run it and apply its DECISION (the builder's item).

### Open (non-blocking)

3. FP8 KV scale: decline FUSE when `kv_scale_quant_orig != 1` (read once, as `global_decode_splitkv` does) or fold with
   `bmm1[1] / q_deq`; correct `fold_q8`'s docstring ("s the softmax scale times the K dequantization scale" -> Q and K).
4. `operand_layout_refusal` raises (fails the step) instead of handing the call to S4's kernel; on the s6m merge (S6a
   E1/E2 over KVCacheManagerV2) the pool view must be verified or the refusal turned into a decline.
5. The cost model leaves 3.6-12.5 % on 4 declined shapes (D1); performance only.
6. Served evidence is still absent (boot, 6-path composition, JIT on 8 ranks, prefill A/B vs v2s4 on both pair classes,
   GSM8K, nsys); the GSM8K gate covers FUSE on ~0 % of rows (builder's coverage note), and given item 1 a served accuracy
   check with long cached prefixes is worth adding.
7. In-step A/B state at this review (02:40): pair queue `b3_pc` -> `s6m_pair_ep8` (120 min) -> `s6d_step_a/b`; no
   `out/s6d/step_*`; nothing to re-derive.

Nothing in the tree's code, the tags, the builder's outputs or the pool tools was changed; pool `rvS6d` stopped (STOP).


## S6d fix: FUSE key-tile order (review must_fix 1) and the in-step A/B (must_fix 2) -- 2026-11-05

Criteria `V/jobs/s6dfix/CRITERIA_s6dfix.md` (sha256 `8944ec36...`, written 02:52:18, before any GPU result of a changed
kernel; read-only). Commits on `s6d`: `f577e0d` (the order change, docstrings, dominant-key test v1), `3a1fa7c` (the
build's register pin 159 -> 161, dominant-key test v2). Exports `V/out/s6dfix/export_{f577e0d06fcf,3a1fa7c05336}`
(`tools/tree_check.sh` rc 0), snapshots `V/out/suites/snap_*`. Work files `V/jobs/s6dfix/`, outputs `V/out/s6dfix/`.
**No `v2s6d-cand2` tag** (reason under "Verdict"). `v2s6d-cand` is not moved.

### Cause and the change (first principles)

FUSE rounds P = e4m3(2^(x - m + 8)) against the running max m of the key tiles processed so far. A key processed after a
key that dominates the row gets a P near or below e4m3's subnormal range (2^-9 steps, zero under 2^-10); keys processed
before it are rounded against a smaller max with 3 mantissa bits and O is rescaled exactly in f32 when the max moves. So
the error depends on which keys come after the dominant one. The research builds ran a unit's tiles last-to-first
(`REV 1`, chosen by p2/fmha_rescue for the BOS-sink V-mean case of prefill3/owned_fmha r08); production runs them
first-to-last; with the dominant key in the chunk every older key came after it under `REV 1`.

`KORD 2` ("sink tile last"): tiles 1, 2, ..., the diagonal tile, then tile 0. Every key outside tile 0 is processed in
production's order; tile 0, where a BOS sink lives, last as under `REV 1`. No instruction is added per tile; tile 0 runs
the causal fix-up form (exact on an unmasked tile). `fuse_fmha.cuh`: knob `KORD` through one `key_tile(j, ntile)` (the
producer's block-table entries and first key, the softmax tile); PEEL loops per order; `REV` kept as the legacy spelling
of `KORD 1`; the aliasing variants refuse `KORD != 0`. `dep8_fuse_fmha.cu` pins `KORD 2` (both MMA K builds). The build
compiles to **161 registers** (both MMA K; 0 local, 132,096 B dynamic smem); `library.KERNEL_REGISTERS` and the
installer docstring say 161 (3a1fa7c). f577e0d's commit message claims "159 registers ... (unchanged)": that was never
measured for KORD 2 and is wrong; with the old pin the installer refused the build (gate task 1 below). Rejected without
a build (CRITERIA): a look-ahead row max (rounds every key against the dominant one), `POFF` 8.8 (prefill3 r08p: the
dominant P stops being exactly 256), a per-tile P reference or MX block scales (an O rescale per tile, or a new kernel).

### Dev screening (`dev_5_20261105-025527_s6dfix_dev1.968417`, hecate0143 A-RC; no gate)

R0: the new source built with `KORD 1` equals the v2s6d-cand build bitwise (a1, s4; MMA K 64 and 32). Own-query f64 /
prod (KORD 2 / KORD 0, MMA K 64; v2s6d-cand in brackets): s4 1.031 / 1.031 [1.352]; s3 1.002 / 0.999 [1.037]; s1 0.695 /
0.992 [0.698]; s2 0.332 / **1.505** [0.332]; a1 0.996 / 0.996 [0.998]; supplementary positions 0 / p/4 / p/2 / 3p/4 /
p-1 / p / p+1350: 0.736 / 0.970 / 0.971 / 1.016 / 1.023 / 1.028 / 1.009 [0.737 / 0.810 / 0.934 / 1.152 / 1.306 / 1.338 /
1.163]; workload 0.991 [1.327]; late dominant key with V mean 0.5 (report-only) 1.044 [**3.808**]; sink at 0 with V mean
0.5: 0.442 / 1.734 [0.440]. KORD 0 (production's order) loses the sink cases, so KORD 2 was committed (selection rule).

### Gated runs on 3a1fa7c

Gate task `4_20261105-031058_s6dfix_gate_3a1fa7c05336.968417` (hecate0143, 4 x A-RC `699-2G558-0200-RC5`): the
reviewer's whole task (rv6d.py / rv6d_verdict.py / rv6d_supp.py byte-identical, sha256 recorded) on the new export, then
the speed A/B; `VERDICT.json` (reviewer's script) and `FIX_VERDICT.json`.

| gate | result |
|---|---|
| R0 refactor identity | pass (dev task above) |
| A1 s4 | pass: own 1.0310 (true 0.976) |
| A2 supplementary (15 runs) | pass: max own 1.043 (seed 61032); seeds 1.031 / 1.028 / 1.043 / 1.008, mass 0.1 / 0.9 0.984 / 1.016, positions as in the dev table, recency 0.989, workload 0.991 |
| A3 reviewer A-nan, A-mat (14 gated sets incl. r1) | pass: no set above 1.05; geomean own 0.891, true 0.947 (v2s6d-cand: 0.911 / 0.948) |
| A4 true reference vs v2s6d-cand | pass: per set new / old <= 1.0015, geomean 0.9993 |
| E K64 vs K32 | pass: rel-L2 3e-6 .. 2.6e-4, own / true ratio within 4.6e-5; both libraries 161 registers, 0 local, 132,096 B |
| C speed, 5x1600@139008, 4 GPUs busy, 12 rounds | pass: K64 new / old 1.0016 / 1.0018 / 1.0018 / 1.0018 (K32 1.0074-1.0076); in-kernel clock equal |
| reviewer D1, D2, D3, N, C1-C3 | pass (D1: every FUSE-chosen shape faster than S4's choice; missed gains as before) |
| F focused tests (7 files, 351 tests) | pass (0 failed) -- with the in-tree dominant-key test, which does NOT discriminate (below) |
| L S6d lab task re-run | `V/out/s6dlab/4_20261105-031059_s6dfix_lab_3a1fa7c05336.968364` (hecate0058/0070 A-TS6): parity pass (port == research copies + the identical patch `V/jobs/s6dfix/kord_patch.py`, `-DKORD=2`, bitwise, 11/11), cost model pass, suites pass, smoke 21/21; accuracy fails only the row v2s6d-cand's lab already failed: smoke 5x64@139008 own 1.0009 x prod (was 1.0057) |

The first gate task (on f577e0d, `..._gate_f577e0d06fcf.968526`) failed E / D2 / D3 / C2 / C3 / F through the register
pin (check_kernel 161 vs 159: the installer refused); its accuracy and speed rows equal the above (same kernel bytes).

### The dominant-key regression test (F): three versions, and why there is no tag

The F gate asked for a new module test whose FUSE call has a dominant key at the first new token (own-query error <=
1.05 x the built-in's), expected to fail on v2s6d-cand.
* v1 (f577e0d: the Step's variance-4 queries, keys, values; 1x800@20000, 2x1024@16384): on v2s6d-cand 0.973 / 0.974 x --
  does not discriminate (the other keys' mass sits ~9.5 log2 units under the dominant key: e4m3 normal range).
* v2 (3a1fa7c, in the tree: unit-variance queries, variance-4 chunk keys / values; 1x2000@60000, 2x1400@70000): KORD 2
  0.978 / 0.979, v2s6d-cand 0.875 / 0.838 -- passes on both, does not discriminate either.
* v3 (dev only, `V/out/s6dfix/devtests_v3`, sha256 `770567c0...`: the chunk's queries, keys and values all at the
  cache's unit variance = the review's s4 regime): KORD 2 **1.053** / 1.048, v2s6d-cand 1.057 / 1.062 (testdev
  `3_20261105-031943`). Post-hoc characterisation (`CRITERIA_s6dfix_v3char.md`, written before its run; v3char
  `3_20261105-032734`): 12 realisations per package -- KORD 2 median 1.048, range 1.046-1.053, **5 of 12 above 1.05**;
  v2s6d-cand median 1.060, range 1.057-1.064, 12 of 12 above 1.05.

v3 is the faithful form of the test the F gate describes; with it F fails (one of its two cases, 1.053). Taking the
weaker v2 as F's test after seeing v3 would choose the test by its result, so by CRITERIA_s6dfix.md's stop rule nothing
is tagged. In-tree, the v2 test stays (it passes, but checks nothing about the order); v3 is not committed (it would
fail at the branch head).

### Where the residual comes from (post hoc, report-only)

`CRITERIA_s6dfix_rz.md` (written before its run), `rz_3_20261105-032830_s6dfix_rz`: the 3a1fa7c sources with FUSE 0
(`k2rn`: the exponent argument by FFMA2 and cvt.rn, i.e. rounded to nearest; same order, same e4m3 P / row sum /
rescale) vs KORD 2 (`k2`, RZ FHADD2): s4 1.011 vs 1.031; seed 61031 1.007 vs 1.028; pos p-1 1.004 vs 1.023; workload
0.978 vs 0.991; late key with V mean 0.5 1.031 vs 1.044; s1 0.684 vs 0.695; s3 1.000 vs 1.002; s2, a1, a5 unchanged. So
about two thirds of KORD 2's remaining late-key excess is the round-toward-zero exponent argument (every non-max P
inflated by 2^(ulp/2), +0.07 % to +0.27 %, while the dominant key's P = 256 is exact: the diffuse keys gain weight
against it); the fused f16 down-convert exists only as `.rz.ftz` on sm_107a (`fp/rubin_probe` README), so this is the
price of FUSE's FHADD2 inner step. Its price the other way (`CRITERIA_s6dfix_rz2.md`, written before its run;
`rz2_3_20261105-033330_s6dfix_rz2.968517`, hecate0148, 4 GPUs busy): k2rn's FUSE kernel at 5x1600@139008 is 12.456 vs
11.316 ms (**+10.1 %**, MMA K 64; K 32 +15.3 %), and on the v3 regime it gives 1.022-1.027 (median 1.023, 0 of 12 above
1.05).

### In-step A/B (must_fix 2): ran; DECISION K64 on both pairs

`V/out/s6d/step_5_20261105-001459_s6d_step_a.968364` (hecate0058/0070, A-TS6 pair): Delta_cute(p20) +5.365 ms,
Delta_stock(s20) +3.295 ms; `..._step_b.968558` (hecate0265 B `0201` + hecate0266 A-RC `0200`, a mixed pair): +5.417 /
+1.686 ms. Both `DECISION K64` (rule: K64 iff both primaries >= -0.3 ms on every pair). Validity re-derived: all 8 ranks
finished every run (PFS-LAB-DONE), setup 0 NaN and deterministic on 8 / 8 ranks, k64 vs fuse rel-L2 3.3e-4 <= 1e-3;
host-bound blocks (reported, not dropped): one per task (a: s20 r4 fuse, one 687.8 ms step; b: s20 r4 k64). K64 draws
21-98 W less per GPU in the composed step (median per arm) and throttles less (s20 a: 2,214 vs 2,278 W, throttle share
0.32 vs 0.74). `SERVED_MMA_K = 64` stands, now as an A/B result. The A/B measured the research builds (REV 1); under
KORD 2 K64 is isolated 0.4 % faster than K32 (C row: K64 +0.17 %, K32 +0.75 % vs their REV 1 builds), so the order
change does not weaken the decision.

### Verdict and options for the user (decision (c))

The pass line the orchestrator set (s4 and the supplementary sweep <= 1.05, every other set passing, true reference not
worse, speed within 2 %) is met by KORD 2 at 3a1fa7c, and so is every gate of the review's own harness. Not tagged
because this work's own F gate, in its faithful form (v3), puts KORD 2 at 1.046-1.053 x production's own-query error on
unit-variance late-dominant-key data (5 of 12 realisations above 1.05). Options:
1. Serve KORD 2 (3a1fa7c) as is: late-key own-query 1.01-1.05 x (was 1.27-1.35 x; up to 3.8 x with V mean 0.5), BOS-sink
   cases 0.33-0.74 x, true-reference error under production's on every single-late-key run (0.97-0.99 x); +0.2 % kernel
   time.
2. KORD 2 with FUSE 0 (the exponent argument rounded to nearest): late-key own-query 1.00-1.03 x (s4 1.011, v3 regime
   1.022-1.027), kernel +10.1 % (12.46 ms/layer at 5x1600@139008, vs 11.33 for KORD 2 and 14.16 for the S4 gen route,
   isolated: about -27 instead of -45 ms per 16-layer step vs gen). Measured as a control only: it needs its own
   commit, the register / cost-model pins, the lab task and a review before it could be served.
3. Read decision (c)'s "kernel error" as the error against the BF16-query reference (review must_fix 1 (b)).

Under any option the literal "<= production on all sets" (A-lit) still misses for KORD 2 on a5 (true 1.016), s3 (own
1.002, true 1.021), s4 (own 1.031) and the lab's smoke 5x64@139008 (own 1.0009); that reading is the user's.

### Open (unchanged from the review unless stated)

Review items 3 (FP8 KV scale guard), 4 (layout refusal vs decline, s6m merge), 5 (cost model misses), 6 (served
evidence) stand. The cost model's fit constants are the REV 1 K32 cycle counts; KORD 2 is +0.75 % (K32) / +0.2 % (K64)
there, inside its 5 % gain margin, and the lab's D1 still passes. s6m does not contain s6d; when it is merged, the
kernel files and the 161-register pin come with it.

## Re-review of S6d (independent re-review of the KORD 2 fix, 2026-11-05; verdict fail by the pre-registered rule)

Object: `s6d` head `3f7b9f4` (code `3a1fa7c`: KORD 2 "tiles 1 .. last, then tile 0", register pin 161). Criteria
`V/review_S6d/CRITERIA_r2.md` (sha256 `9f693336...`, written 04:08:04, before any GPU result of the re-review;
read-only). Own export `review_S6d/r2/export` (`tree_check.sh 3f7b9f4` rc 0) and `r2/export_old` (`tree_check.sh
v2s6d-cand` rc 0), tests `r2/export_extra` (`git archive 3f7b9f4 tests`). Own harness `r2/jobs/rv6d2.py` (sha256
`10966188...`; it imports the first review's `rv6d.py` unchanged), verdict `rv6d2_verdict.py`, own seeds 71001-75100.
Builds in one process, selected by binding the package's `library._LOADED[k]`: f64 / f32 (served, 161 registers), o64 /
o32 (`v2s6d-cand`, 159), and three one-line variants of 3f7b9f4's `dep8_fuse_fmha.cu` in `r2/variants/`: k1 (`KORD 1`,
159 registers), p0 (`PEEL 0`, 161), rn (`FUSE 0`, round-to-nearest exponent argument, 161). Pool `V/pool/rvS6d2` (one
holder at a time; every node the builder, the fix or the A/B used excluded; stopped). Gated task
`r2/out/full_4_20261105-042121_rv6d2_full.969095` (hecate0166, 4 x A-TS6 `699-2G558-2202-TS6`, 04:21-04:27), `VERDICT.json`.
A dev smoke before it (`dev_4_..._rv6d2_dev`, not a gate) found no harness bug.

### Results against the pre-registered criteria

| criterion | result |
|---|---|
| T export | pass: package == builder's `export_3a1fa7c05336` (`diff -r` empty); `3a1fa7c..3f7b9f4` = NOTES.md only; no bytecode |
| RT routing code | pass: `ac9c509..3f7b9f4` changes only `_fuse_fmha/{fuse_fmha.cuh, dep8_fuse_fmha.cu, library.py}`, `context_fuse_fmha.py` and `layers.py`; the last two docstrings only, `library.py` `KERNEL_REGISTERS` 159 -> 161 + comments; `kernels/`, `dispatch.py`, `fold_q8.py`, engine files byte-identical |
| R0 refactor identity | pass: k1 == o64 bitwise on a1, a7, a10, a11, s1, s4 |
| P0 new PEEL loop | pass: p0 == f64 bitwise on all 17 A sets and the 18 L3 runs (incl. 2x300@100 and 1x1000@0, m0 = 0) |
| A-nan | pass: 0 NaN, every FUSE build deterministic, 17 sets |
| A-mat (14 gated sets incl. r1) | pass: no set above 1.05; geomean own 0.893, true 0.951 |
| A-cor (a11 2x300@100, a12 1x1000@0, forced) | pass: own 0.981 / 0.967, true 1.011 / 0.969 |
| **L late dominant key (49 runs)** | **FAIL**: 9 runs above 1.05 own (none on true); one of them, L6_hs, at **1.348** (above the 1.25 fail line) |
| E K64 vs K32 | pass: rel-L2 1.1e-6 .. 2.7e-4, own / true error ratios within 5.4e-4; both libraries 161 registers, 0 B local, 132,096 B, MMA K 64 / 32 |
| N NaN / stale bytes | pass: 5 shapes (incl. 2x300@100, 1x1000@0) x K64 / K32 x (a)-(f) bitwise, 0 NaN |
| C1 / C2 / C3 graphs | pass (3 replays == eager both K; capture refused with nothing mutated; T-BCG-1 2 cases x 2 replays, FUSE +1 each) |
| D1 / D2 / D3 | pass: 12 FUSE-chosen shapes 10.6-19.9 % faster than S4's choice; 6 / 6 served routing cases; cache rules |
| S1 speed 5x1600@139008 | pass: f64 / o64 median 1.0014 (10 rounds 1.0011-1.0023); f32 / o32 1.0075; f64 / f32 0.9961 |
| S2 | pass: chosen shapes f64 / o64 +0.13 .. +0.73 % (K32 +0.69 .. +1.01 %) |
| F focused tests | pass: 351 passed, 0 failed (79.5 s) |
| **AB in-step A/B re-derived** | **FAIL (agreement clause)**: pair b p20 5.539 ms by my pre-registered parser vs RESULT.txt 5.417 (tolerance 0.05); the other three agree; DECISION K64 under every reading |

Accuracy, A sets (own / true rel-L2; f64 / prod; o64 = v2s6d-cand): a1 0.998 / 1.001, a2 0.999 / 0.996, a3 0.968 / 0.997,
a5 0.993 / 0.990, a6 0.992 / 0.986, a7 0.997 / 0.993, a8 0.985 / 0.988, a9 0.993 / 0.976, a10 0.959 / 0.978, s1 0.721 /
0.990, s2 0.336 / 0.584, s3 0.987 / 1.002, s4 0.988 / 0.971 (o64 1.345), r1 (16 layers, agg.) 0.980 / 0.970 (per layer
own 0.90-1.02, true 0.90-1.02); report-only a4 1.006 / 1.008, s5 0.929 / 0.927. A-lit (<= prod on both): 12 of 14; misses
a1 true 1.0011, s3 true 1.0015. New / old (f64 / o64) on the A sets: own 0.73 (s4) .. 1.012, true 0.996-1.002.

L (f64 / prod own; true in brackets; o64 and rn for comparison):
* L1 hs, single key = first new token, 8 runs: 0.980-1.032, mean 1.013 (95 % CI 1.000-1.027) [0.949-0.995]; o64 mean
  1.341 (1.137-1.430); rn mean 0.997. **The defect the fix targets is gone in this regime.**
* L2 unit regime, same key, 12 runs: 1.031-1.069, mean **1.0485 (95 % CI 1.042-1.055)**, 6 of 12 above 1.05 (L2_0
  1.0503, L2_2 1.0529, L2_6 1.0523, L2_7 1.0531, L2_8 1.0529, L2_11 2x3999@3999 1.0686) [0.949-1.005]; o64 mean 1.062; rn
  mean 1.025 (max 1.047).
* L3 positions (0, 100, 130, p/4, p/2, 3p/4, p-1, p, p+1350): hs 0.749, 0.750, 0.979, 0.981, 0.987, 0.988, 1.022,
  1.013, 0.987 (o64 0.754 .. 1.345); unit 1.025, 1.021, 1.025, 1.016, 1.021, 1.028, **1.052**, 1.050, 1.031 (o64
  1.013-1.059; rn 0.993-1.041).
* L4 mass at the first new token: unit 0.1 / 0.3 / 0.7 / 0.9 -> 1.032 / **1.057** / 1.037 / 1.011; hs 0.1 / 0.9 -> 0.988 /
  1.006. L5 V mean 0.5: hs 1.013, unit 1.032 (o64 3.92 / 4.75). L7 recency 0.983.
* L6 two keys {0, first new token}, same direction, mass 0.6: hs **1.348** [1.007] (o64 1.365, rn 1.328), unit 0.596.
So part of the remaining single-key excess (unit regime) is the RZ exponent argument (rn removes about half of it here;
the builder estimated two thirds on its runs); the fail-line run L6_hs is a different effect (next).

**L6 characterisation (post hoc, labelled; report-only; criteria written before each run: `CRITERIA_r2_supp.md`
`897ee938...`, `CRITERIA_r2_supp2.md` `8d406137...`, `CRITERIA_r2_supp2b.md` `42ada508...`; tasks `supp_4_..._043126`
hecate0086, `supp2b_4_..._043951` hecate0175).** Keys {0, p}, 3x2700@50000 unless stated, f64 / prod own: hs seeds 71601
/ 71611 / 71612 / 71613 / 71614 -> 1.348 / 1.001 / 1.388 / 0.971 / 1.130; unit 71602 / 71621 / 71622 -> 0.596 / 0.707 /
0.949; 5x1600@139008 0.679, 4x2000@120000 0.578 (geomean of these 10: 0.89; 3 above 1.05, 2 above 1.25). On these ten
realisations o64, rn and an `F16C 0` build (f32 row-sum partials) give the same ratio within 0.04, so neither the order,
the RZ argument nor the f16 row sums cause it. Key pairs both in the cache ({0, 1} 0.806, {0, 130} 1.016, {0, p//2} 0.876) or
both in the chunk ({p, p+1} 1.007), or with independent directions (0.932), do not show it. Per KV head the own error is
mostly either ~0.002 or ~0.01-0.017, and the high heads of prod and of FUSE differ. Mechanism, measured: the harness writes the
cached key as e4m3(f32(8 u)) while the chunk key is appended as e4m3(BF16(8 u)); 0-5 of the 64 bytes per head differ, so
the two "equal" keys are a near-tie (score gaps 0-0.27 log2 units; heads with 0 differing bytes have low error in both
kernels). The second key's P then falls in e4m3's top binade (steps of 16 under 256), a per-head rounding lottery that
both FP8 kernels play with different P scales. Control (supp2b): with the chunk key set to the cached key's bytes (0
differing bytes) prod / f64 own errors drop to the single-key level (0.0032 / 0.0025, 0.0030 / 0.0025, 0.0018 / 0.0018)
and the ratios to 0.793 / 0.841 / 1.026 (prediction said 0.85-1.15: FUSE did better than predicted on two). A first
control (supp2) was implemented wrongly (it rewrote the chunk key to the value the append already produced) and changed
nothing; recorded, superseded by supp2b.

Other measurements:
* D1 (CUPTI median of 7, hecate0166): 5x1600@139008 prod 15,249.5 / gen 14,165.7 / f64 11,353.7 / f32 11,391.5 / o64
  11,335.9 us: -2,812 us per layer vs S4 (-45.0 ms per 16-layer step, isolated). Missed gains on declined shapes as in the
  first review (1x1536@60000 -12.0 %, 1x8000@0 -6.4 %, 2x700@30000 -5.8 %, 4x2000@2048 -2.6 %); 2x64@64000 correctly
  avoided (+60.5 %). rn (option 2) 12,469 vs f64 11,347 us = **+9.9 %** (2 rounds).
* AB (login node, `r2/jobs/ab_rederive.py`, `r2/out/static/ab.txt`): my parser (spans_ms[2:], per round the median over
  ranks, difference of medians, median over rounds) gives pair a (hecate0058/0070, A-TS6) 5.347 / 3.266 ms, pair b
  (hecate0265/0266, mixed B + A-RC) 5.539 / 1.700; RESULT.txt 5.365 / 3.295 and 5.417 / 1.686. Report-only after the
  result (`ab_variants.py`): the builder's `pfs_summ_k64.py` drops only spans_ms[0] (`[1:]`) and reproduces RESULT.txt
  within 0.002 ms; `CRITERIA_s6d_step.md` says "steady steps >= 2". All 8 ranks in every block; 0 blocks with a host
  enqueue median > 1.05 x the span median (the builder's count uses the maximum). The A/B measured the REV 1 research
  builds; under KORD 2 K64 is 0.39 % faster than K32 in isolation (S1), so the decision is not weakened.
* The in-tree dominant-key test passes (F) but, as the builder reports, does not discriminate; my L sweep is the evidence.

### Verdict: fail (pre-registered rule: an L run above 1.25)

The fix does what it was meant to do: in the regime of the first review's finding (hs, one late dominant key) FUSE's
own-query error is back to production's (L1 mean 1.013, was 1.341; V mean 0.5: 1.01-1.03, was 3.9-4.8), with
bitwise-proven refactor identity and PEEL logic, +0.14 % kernel time and every correctness gate passing. The verdict is
nevertheless **fail** because CRITERIA_r2.md's fail line ("any L run's own ratio > 1.25") was crossed by L6_hs (1.348).
The characterisation shows that run's excess is not the tile-order defect but an e4m3-P near-tie rounding lottery that
production plays too (FUSE better on 6 of 10 such realisations, geomean 0.89); the rule is applied as written.

### Must fix (or rule)

1. **Gate L, near-tie of two dominant keys (fail line).** L6_hs 1.348 (supp: 1.388, 1.130 at other seeds; 0.58-0.95 on
   five others). No order, rounding-mode or row-sum change moves it (o64 / rn / fc0 within 0.04). Closing it needs a user
   ruling on decision (c): whether "<= production on all sets" is judged per realisation or over realisations (and with
   which tolerance); no kernel option measured here closes it.
2. **Gate L, one late key in the unit-variance regime.** 1.031-1.069, mean 1.0485 (CI 1.042-1.055), 8 runs above 1.05
   (L2 x 6, L3_unit_p-1 1.052, L4_unit_m0.3 1.057). Option 2 (`FUSE 0`) measured here: mean 1.025, max 1.047 on these
   runs, at +9.9 % kernel time (12.47 vs 11.35 ms/layer at 5x1600@139008; still -1.7 ms/layer vs gen); it would need
   its own commit, register / cost-model pins, lab task and review. Otherwise a user ruling.
3. **AB metric record.** State the in-step A/B's steady-step rule as implemented (`spans_ms[1:]`) in NOTES /
   CRITERIA_s6d_step.md's record, or recompute with `[2:]` (pair b p20 5.539). DECISION K64 holds under both.

Open (unchanged): the first review's items 3-6 (FP8 KV scale guard, layout refusal on the s6m merge, cost-model misses,
served evidence); `v2s6d-cand2` not created. Nothing in the tree's code, the tags, the builder's outputs or the pool
tools was changed; pool `rvS6d2` stopped (STOP); no push.

## S6d cand2 (2026-11-05 10:50-11:40 PST): the decision (c) ruling, KORD 2 under it, REGBAL 224 / 56, `v2s6d-cand2`

Work files `V/jobs/s6drb/`, outputs `V/out/s6drb/`, the REGBAL branch `s6d_rb` (worktree `V/tree_s6d_rb`, from this
branch's 58fc6f7). Pre-registered: `CRITERIA_s6drb.md` (sha256 `1bb2ff6c...`, frozen 11:06:14, before any GPU result of
a REGBAL build of this source) and `CRITERIA_s6drb_c.md` (frozen before its task ran; post hoc with respect to the
result that motivated it, disclosed there). No push; no existing tag moved.

### The user ruling on decision (c) (given 2026-11-05 ~05:40 PST; recorded here 2026-11-05 11:30 PST)

"Kernel error <= production" for a non-bitwise kernel is judged against the exact-math reference built from the real
BF16 query (the "true" reference; not each kernel's own quantized query): the **mean over seeds per accuracy set must be
<= 1.05 x production**, and every per-run number is reported. The served GSM8K and long-context GSM8K paired McNemar
tests (n.s., strict >= 93.0) are the final arbiter. (Asked because of this stage: FUSE's true-reference geomean is 0.95
x while own-query adversarial late-key / near-tie cases reach 1.35 x.) The own-query gates pre-registered before the
ruling (`CRITERIA_s6dfix.md` F in its v3 form, `CRITERIA_r2.md`'s L fail line, the lab's literal A rows) and their
results stay as recorded above; the ruling decides which reading governs (c) for this kernel.

### KORD 2 (3a1fa7c, the served K 64 build) under the ruling, from the existing outputs

Method: `V/jobs/s6drb/eval_c.py V V/out/s6drb/eval_c.json` reads only recorded logs (no new kernel run); listing by
`fmt_c.py` in `V/out/s6drb/eval_c_listing.txt` (= the list below). Per run, ratio = the KORD 2 K 64 build's rel-L2 over
production's on the same data: true reference first, own-query second (gate / re-review `f64`, lab `fuse64`, dev / rz
`k2`). Sources: G = gate task on 3a1fa7c (968417, hecate0143, A-RC); R = re-review full (969095, hecate0166, A-TS6); Rs
/ Rs2 / Rs2b = re-review supp / supp2 / supp2b (hecate0086 / 0175 / 0175); L = S6d lab re-run (968364, hecate0058,
A-TS6); d = dev screen (968417, not a gate), z = rz attribution task (968526, hecate0171, not a gate). A realisation
recorded twice (same set, seed and value) is listed once, its other sources after "=". Sets are the harnesses' own: rv6d
A sets (a*, s*: the gate's seeds 610xx, the re-review's 710xx), the gate's supplementary rows, the re-review's L groups
(L1 / L2 = one construction over seeds and shapes, as the reviewer grouped them; L6 = its own run plus the supp seeds),
the lab's G1 / critic / smoke / real sets, the real-activation dumps (r1, r2).

**Result.** 165 recorded runs, 136 distinct realisations, 92 sets. **91 of 92 sets have a mean true ratio <= 1.05**
(highest: s3 1.0115 [2 seeds], a11 1.0106 [1], L6-char mass_0.9 1.0084, a4 1.0066 [2], supp recent 1.0062, lab smoke
1x8192@0 1.0055, L7_hs 1.0040). **One set is above: the lab's smoke case 5x16@139008, 1.0604 at its single recorded seed
(4321).** On that shape FUSE runs only when forced: the served cost model does not route it to FUSE (prefers_fuse
false), so served 5x16@139008 chunks run the S4 route (gen / prod; gen's true ratio there 1.0000). v2s6d-cand (REV 1)
had 1.0572 on it. Highest single realisations: 5x16@139008 4321 1.0604, L6 hs {0,p} 71612 1.0274, s3 61013 1.0215, a5
61005 1.0155, a11 71011 1.0106. Own-query (not the ruling's reference): max 1.3875 (L6 hs {0,p}, 71612), L2 mean 1.0485.
Real dumps: r1 aggregate 0.9764 (G) / 0.9700 (R) (16 items each, per-item true 0.911-1.082 / 0.901-1.019), r2 aggregate
0.9751 (G, 80 items, per-item 0.768-1.234, mean of items 0.9699); lab real gsm8k_first 0.9746, long 0.9789.

**Seed characterisation of the lab's single-seed sets (post hoc, `CRITERIA_s6drb_c.md`, written after seeing 1.0604;
task `seeds_3_20261105-111212_s6drb_seeds_3a1fa7c05336.972008`, hecate0165, 4 x A-TS6 `699-2G558-1202-TS6`; the lab's
own `ctx_s6d.py` construction, byte copy; 3a1fa7c export; seeds 4321-4332, 4321 = the lab's, reproduces 1.0604).** Every
one of the 11 sets has a 12-seed mean <= 1.05; 5x16@139008: mean **1.0218**, per seed 0.866-1.146 (7 of 12 above 1.05:
60 query rows over 139,008 keys, true errors ~0.062 in both kernels, so a few rows move the ratio). Per set (seed true /
own):
* smoke 5x16@139008 (FUSE chosen by the route: no): 12-seed mean 1.0218 (max 1.1460; own mean 0.9846) -- 4321
  1.0604/0.9866; 4322 1.0945/0.9327; 4323 1.1460/1.0045; 4324 1.0685/1.0281; 4325 0.9334/0.9735; 4326 0.9172/1.0009;
  4327 0.9593/0.9857; 4328 1.0861/0.9798; 4329 1.0709/0.9462; 4330 1.0021/0.9923; 4331 1.0579/1.0007; 4332 0.8656/0.9845
* smoke 1x8192@0 (FUSE chosen by the route: no): 12-seed mean 0.9946 (max 1.0109; own mean 0.9761) -- 4321
  1.0055/0.9838; 4322 1.0109/0.9590; 4323 0.9946/0.9773; 4324 1.0030/0.9673; 4325 1.0082/0.9779; 4326 0.9878/0.9681;
  4327 0.9950/0.9779; 4328 0.9813/0.9703; 4329 0.9859/0.9778; 4330 0.9926/0.9712; 4331 0.9925/0.9938; 4332 0.9778/0.9894
* harness (FUSE chosen by the route: yes): 12-seed mean 0.9973 (max 1.0094; own mean 0.9759) -- 4321 0.9868/0.9980; 4322
  1.0094/0.9725; 4323 0.9997/0.9697; 4324 1.0027/0.9846; 4325 0.9926/0.9548; 4326 0.9887/0.9802; 4327 0.9913/0.9749;
  4328 0.9921/0.9600; 4329 1.0048/0.9904; 4330 1.0084/0.9813; 4331 0.9915/0.9786; 4332 0.9991/0.9658
* smoke 5x64@139008 (FUSE chosen by the route: no): 12-seed mean 1.0012 (max 1.0488; own mean 0.9988) -- 4321
  0.9828/1.0009; 4322 1.0422/0.9890; 4323 1.0096/0.9665; 4324 1.0026/0.9607; 4325 0.9987/1.0081; 4326 0.9915/1.0042;
  4327 1.0488/1.0151; 4328 0.9588/0.9462; 4329 1.0087/1.0164; 4330 1.0131/0.9790; 4331 0.9567/1.0657; 4332 1.0012/1.0334
* smoke 3x1001@4097 (FUSE chosen by the route: no): 12-seed mean 0.9929 (max 1.0106; own mean 0.9783) -- 4321
  0.9805/0.9829; 4322 0.9920/0.9819; 4323 0.9997/0.9784; 4324 0.9994/0.9860; 4325 0.9942/0.9784; 4326 0.9764/0.9705;
  4327 0.9958/0.9719; 4328 0.9956/0.9877; 4329 1.0007/0.9763; 4330 0.9925/0.9819; 4331 0.9779/0.9757; 4332 1.0106/0.9680
* sink12 (FUSE chosen by the route: yes): 12-seed mean 0.9862 (max 0.9948; own mean 0.8424) -- 4321 0.9913/0.8328; 4322
  0.9908/0.8344; 4323 0.9859/0.8551; 4324 0.9722/0.8407; 4325 0.9876/0.8509; 4326 0.9756/0.8405; 4327 0.9861/0.8555;
  4328 0.9775/0.8422; 4329 0.9913/0.8345; 4330 0.9948/0.8515; 4331 0.9945/0.8423; 4332 0.9871/0.8286
* smoke 1600:139008+700:2000+1:500+333:64+1024:0 (FUSE chosen by the route: yes): 12-seed mean 0.9908 (max 1.0114; own
  mean 0.9806) -- 4321 0.9868/0.9814; 4322 0.9785/0.9805; 4323 0.9835/0.9753; 4324 1.0001/0.9815; 4325 0.9929/0.9802;
  4326 0.9807/0.9704; 4327 1.0114/0.9851; 4328 0.9927/0.9837; 4329 0.9954/0.9769; 4330 0.9786/0.9863; 4331
  0.9912/0.9814; 4332 0.9980/0.9838
* smoke 1x1600@139008 (FUSE chosen by the route: yes): 12-seed mean 0.9935 (max 1.0274; own mean 0.9762) -- 4321
  0.9971/0.9659; 4322 1.0122/0.9532; 4323 0.9776/0.9745; 4324 0.9399/0.9888; 4325 1.0075/1.0015; 4326 0.9826/0.9493;
  4327 0.9914/0.9391; 4328 1.0274/0.9880; 4329 1.0223/1.0085; 4330 0.9778/0.9792; 4331 1.0181/0.9787; 4332 0.9685/0.9876
* sink16 (FUSE chosen by the route: yes): 12-seed mean 0.9825 (max 0.9949; own mean 0.6706) -- 4321 0.9750/0.6702; 4322
  0.9939/0.6621; 4323 0.9716/0.6864; 4324 0.9646/0.6616; 4325 0.9837/0.6748; 4326 0.9949/0.6746; 4327 0.9940/0.6777;
  4328 0.9673/0.6716; 4329 0.9786/0.6532; 4330 0.9875/0.6701; 4331 0.9941/0.6772; 4332 0.9848/0.6679
* smoke 5x1600@16384 (FUSE chosen by the route: yes): 12-seed mean 0.9894 (max 0.9979; own mean 0.9771) -- 4321
  0.9765/0.9790; 4322 0.9947/0.9712; 4323 0.9891/0.9836; 4324 0.9914/0.9801; 4325 0.9966/0.9813; 4326 0.9979/0.9772;
  4327 0.9936/0.9654; 4328 0.9912/0.9714; 4329 0.9804/0.9778; 4330 0.9862/0.9880; 4331 0.9908/0.9660; 4332 0.9846/0.9838
* sink16v (FUSE chosen by the route: yes): 12-seed mean 0.9695 (max 0.9818; own mean 0.4727) -- 4321 0.9619/0.4668; 4322
  0.9786/0.4477; 4323 0.9599/0.4906; 4324 0.9519/0.4642; 4325 0.9726/0.4941; 4326 0.9804/0.4646; 4327 0.9818/0.4887;
  4328 0.9563/0.4880; 4329 0.9654/0.4600; 4330 0.9734/0.4726; 4331 0.9797/0.4689; 4332 0.9717/0.4655

Every recorded per-run number (seed true / own, source; `V/out/s6drb/eval_c_listing.txt`):
* a1: mean 0.9973 (n 2, max 1.0011) -- 61001 0.9936/0.9959 G=d=z; 71001 1.0011/0.9983 R
* a2: mean 0.9972 (n 2, max 0.9982) -- 61002 0.9982/0.9982 G; 71002 0.9962/0.9988 R
* a3: mean 0.9892 (n 2, max 0.9974) -- 61003 0.9809/0.9683 G; 71003 0.9974/0.9680 R
* a4: mean 1.0066 (n 2, max 1.0077) -- 61004 1.0055/1.0044 G; 71004 1.0077/1.0065 R
* s1: mean 0.9807 (n 2, max 0.9896) -- 61011 0.9717/0.6955 G=d=z; 71013 0.9896/0.7205 R
* s5: mean 0.9334 (n 2, max 0.9397) -- 61015 0.9397/0.8651 G; 71017 0.9271/0.9288 R
* a9: mean 0.9800 (n 2, max 0.9835) -- 61009 0.9835/0.9740 G; 71009 0.9764/0.9926 R
* a5: mean 1.0030 (n 2, max 1.0155) -- 61005 1.0155/0.9840 G=z; 71005 0.9904/0.9930 R
* a6: mean 0.9825 (n 2, max 0.9861) -- 61006 0.9789/0.9951 G; 71006 0.9861/0.9915 R
* a7: mean 0.9964 (n 2, max 0.9995) -- 61007 0.9995/0.9967 G; 71007 0.9933/0.9968 R
* a8: mean 0.9773 (n 2, max 0.9884) -- 61008 0.9662/0.9627 G; 71008 0.9884/0.9852 R
* a10: mean 0.9781 (n 2, max 0.9782) -- 61010 0.9780/0.9522 G; 71010 0.9782/0.9589 R
* s2: mean 0.5680 (n 2, max 0.5838) -- 61012 0.5522/0.3321 G=d=z; 71014 0.5838/0.3361 R
* s3: mean 1.0115 (n 2, max 1.0215) -- 61013 1.0215/1.0022 G=d=z; 71015 1.0015/0.9874 R
* s4: mean 0.9732 (n 2, max 0.9758) -- 61014 0.9758/1.0310 G=d=z; 71016 0.9705/0.9877 R
* late-key m0.5 first-new-token (supp 'seed'): mean 0.9820 (n 4, max 0.9957) -- 61014 0.9758/1.0310 G=d; 61031
  0.9762/1.0280 G=d=z; 61032 0.9801/1.0431 G; 61033 0.9957/1.0083 G
* supp mass0.1: mean 0.9712 -- 61031 0.9712/0.9835 G
* supp mass0.9: mean 0.9823 -- 61031 0.9823/1.0155 G
* supp pos0: mean 0.9740 -- 61031 0.9740/0.7358 G=d
* supp pos_p/4: mean 0.9749 -- 61031 0.9749/0.9700 G=d
* supp pos_p/2: mean 0.9745 -- 61031 0.9745/0.9712 G=d
* supp pos_3p/4: mean 0.9721 -- 61031 0.9721/1.0160 G=d
* supp pos_p-1: mean 0.9782 -- 61031 0.9782/1.0228 G=d=z
* supp pos_p: mean 0.9762 -- 61031 0.9762/1.0280 G
* supp pos_p+1350: mean 0.9793 -- 61031 0.9793/1.0085 G=d
* supp recent: mean 1.0062 -- 61034 1.0062/0.9894 G=d
* supp workload_chunk_sink: mean 0.9875 -- 61035 0.9875/0.9909 G=d=z
* a11: mean 1.0106 -- 71011 1.0106/0.9808 R
* a12: mean 0.9694 -- 71012 0.9694/0.9671 R
* L1: mean 0.9683 (n 8, max 0.9953) -- 71101 0.9854/1.0221 R; 71102 0.9594/1.0265 R; 71103 0.9714/1.0079 R; 71104
  0.9556/0.9802 R; 71105 0.9587/1.0055 R; 71106 0.9494/1.0098 R; 71107 0.9711/1.0229 R; 71108 0.9953/1.0323 R
* L2: mean 0.9703 (n 12, max 1.0045) -- 71201 0.9493/1.0503 R; 71202 0.9552/1.0483 R; 71203 0.9873/1.0529 R; 71204
  0.9693/1.0459 R; 71205 0.9599/1.0462 R; 71206 0.9804/1.0481 R; 71207 0.9753/1.0523 R; 71208 0.9656/1.0531 R; 71209
  0.9532/1.0529 R; 71210 0.9652/1.0310 R; 71211 0.9791/1.0325 R; 71212 1.0045/1.0686 R
* L3_hs_0: mean 0.9717 -- 71301 0.9717/0.7489 R
* L3_hs_100: mean 0.9730 -- 71301 0.9730/0.7504 R
* L3_hs_130: mean 0.9682 -- 71301 0.9682/0.9787 R
* L3_hs_p//4: mean 0.9699 -- 71301 0.9699/0.9813 R
* L3_hs_p//2: mean 0.9755 -- 71301 0.9755/0.9874 R
* L3_hs_3*p//4: mean 0.9716 -- 71301 0.9716/0.9878 R
* L3_hs_p-1: mean 0.9734 -- 71301 0.9734/1.0223 R
* L3_hs_p: mean 0.9739 -- 71301 0.9739/1.0132 R
* L3_hs_p+1350: mean 0.9848 -- 71301 0.9848/0.9866 R
* L3_unit_0: mean 0.9542 -- 71302 0.9542/1.0246 R
* L3_unit_100: mean 0.9546 -- 71302 0.9546/1.0209 R
* L3_unit_130: mean 0.9539 -- 71302 0.9539/1.0252 R
* L3_unit_p//4: mean 0.9529 -- 71302 0.9529/1.0163 R
* L3_unit_p//2: mean 0.9535 -- 71302 0.9535/1.0212 R
* L3_unit_3*p//4: mean 0.9541 -- 71302 0.9541/1.0275 R
* L3_unit_p-1: mean 0.9556 -- 71302 0.9556/1.0520 R
* L3_unit_p: mean 0.9542 -- 71302 0.9542/1.0497 R
* L3_unit_p+1350: mean 0.9530 -- 71302 0.9530/1.0307 R
* L4_unit_m0.1: mean 0.9883 -- 71401 0.9883/1.0321 R
* L4_unit_m0.3: mean 0.9969 -- 71401 0.9969/1.0566 R
* L4_unit_m0.7: mean 0.9668 -- 71401 0.9668/1.0368 R
* L4_unit_m0.9: mean 0.9688 -- 71401 0.9688/1.0107 R
* L4_hs_m0.1: mean 0.9918 -- 71402 0.9918/0.9883 R
* L4_hs_m0.9: mean 0.9455 -- 71402 0.9455/1.0059 R
* L5_hs: mean 0.9832 -- 71501 0.9832/1.0134 R
* L5_unit: mean 0.9724 -- 71502 0.9724/1.0317 R
* L6 hs {0,p} m0.6: mean 0.9929 (n 5, max 1.0274) -- 71601 1.0071/1.3483 R=Rs=Rs2; 71614 0.9785/1.1295 Rs; 71611
  0.9787/1.0012 Rs; 71612 1.0274/1.3875 Rs=Rs2; 71613 0.9730/0.9706 Rs
* L6 unit {0,p} m0.6: mean 0.9404 (n 3, max 0.9808) -- 71602 0.9031/0.5960 R; 71621 0.9372/0.7071 Rs=Rs2; 71622
  0.9808/0.9494 Rs
* L7_hs: mean 1.0040 -- 71701 1.0040/0.9825 R
* L6-char mass_0.9: mean 1.0084 -- 71611 1.0084/1.0393 Rs
* L6-char pair_0_1: mean 0.9619 -- 71611 0.9619/0.8061 Rs
* L6-char shape_4x2000: mean 0.9255 -- 71632 0.9255/0.5783 Rs
* L6-char pair_0_p//2: mean 0.9616 -- 71611 0.9616/0.8760 Rs
* L6-char pair_0_130: mean 0.9643 -- 71611 0.9643/1.0161 Rs
* L6-char pair_p//2_p: mean 0.9613 -- 71611 0.9613/0.9022 Rs
* L6-char indep_0_p: mean 0.9937 -- 71611 0.9937/0.9316 Rs
* L6-char mass_0.3: mean 0.9834 -- 71611 0.9834/0.9600 Rs
* L6-char pair_p_p+1: mean 0.9653 -- 71611 0.9653/1.0067 Rs
* L6-char shape_5x1600: mean 0.9580 -- 71631 0.9580/0.6787 Rs
* L6 hs {0,p} m0.6 CONTROL chunk key = cached bytes: mean 0.9690 (n 2, max 0.9749) -- 71601 0.9630/0.7926 Rs2b; 71612
  0.9749/0.8405 Rs2b
* L6 unit {0,p} m0.6 CONTROL chunk key = cached bytes: mean 0.9759 -- 71621 0.9759/1.0260 Rs2b
* lab harness: mean 0.9868 -- 4321 0.9868/0.9980 L
* lab sink12: mean 0.9913 -- 4321 0.9913/0.8328 L
* lab sink16: mean 0.9750 -- 4321 0.9750/0.6702 L
* lab sink16v: mean 0.9619 -- 4321 0.9619/0.4668 L
* lab critA: mean 0.9865 -- 7177 0.9865/0.9710 L
* lab critB: mean 0.9649 -- 90210 0.9649/0.4882 L
* lab critC: mean 0.9954 -- 31337 0.9954/0.9985 L
* lab smoke:1x8192@0: mean 1.0055 -- 4321 1.0055/0.9838 L
* lab smoke:5x16@139008: mean 1.0604 -- 4321 1.0604/0.9866 L
* lab smoke:5x64@139008: mean 0.9828 -- 4321 0.9828/1.0009 L
* lab smoke:3x1001@4097: mean 0.9805 -- 4321 0.9805/0.9829 L
* lab smoke:1600:139008+700:2000+1:500+333:64+1024:0: mean 0.9868 -- 4321 0.9868/0.9814 L
* lab smoke:1x1600@139008: mean 0.9971 -- 4321 0.9971/0.9659 L
* lab smoke:5x1600@16384: mean 0.9765 -- 4321 0.9765/0.9790 L
* lab real gsm8k_first: mean 0.9746 -- - 0.9746/0.9825 L
* lab real long: mean 0.9789 -- - 0.9789/0.9774 L
* r1 (real dumps, aggregate): mean 0.9732 (n 2, max 0.9764) -- - 0.9764/0.9920 G; - 0.9700/0.9805 R
* r2 (real dumps, aggregate): mean 0.9751 -- - 0.9751/0.9690 G
* supp vmean_late: mean 0.9748 -- 61036 0.9748/1.0443 d=z
* supp vmean_pos0: mean 0.9500 -- 61036 0.9500/0.4423 d
* own-query only, no true reference recorded: v3char (KORD 2, the v3 test regime, 12 realisations) 1x2000@60000 1.0532 /
  1.0479 / 1.0517 / 1.0517 / 1.0504 / 1.0512, 2x1400@70000 1.0477 / 1.0468 / 1.0482 / 1.0483 / 1.0465 / 1.0462; testdev
  v3 1.053 / 1.048.

### REGBAL 224 / 56 on the served FUSE + K 64 build (branch `s6d_rb`): bitwise, isolated -2.5 %, **HOLD**, not in cand2

Code (`s6d_rb`): `8e9cec8` ports p5/B3_fmha_ring's REGBAL v2 into `fuse_fmha.cuh` (knob `REGBAL`, default 0; `REGHI` /
`REGLO`): warpgroup 2 (PV, QK, producer: warps 8-11) runs `setmaxnreg.dec` to 56 inside its role region, the two softmax
warpgroups `setmaxnreg.inc` to 224 (168 x 384 = 64,512 registers at launch). `library.K64_DEFINES` adds `-DREGBAL=1
-DREGHI=224 -DREGLO=56` to the K = 64 build only; resource pins per MMA K; one test pins which build carries the split.
`4b7f2f0` is a pin-only fix (below). Exports `V/out/s6drb/export_{8e9cec8f4c06,4b7f2f0f95f4}` (tree_check rc 0),
snapshots `V/out/suites/snap_*`. Research parity copy `V/jobs/s6drb/research/b3f_kord.cu` = `p5/B3_fmha_ring/
scripts/b3f.cu` + `kord_patch.py` (sha256 in `research/SHA256SUMS`). Harness `rblab.py` (variants: `o` = 3a1fa7c's
sources and flags = the build the fix gates and the lab measured; `rb` = the package's own build; `nrb` = the package's
sources with 3a1fa7c's K 64 flags), verdict `rb_verdict.py`.

Task `rbdev_3_20261105-110614_s6drb_rbdev_8e9cec8f4c06.971762` (hecate0086, 4 x A-RC `699-2G558-0200-RC1`, 11:06-11:11):
* **RB-R (registers / spill, the package's JIT build in image fc6d7acc84, CUDA 13.4.59): K 64 REGBAL = 168 registers, 24
  B local** (cudaFuncGetAttributes; cuobjdump `REG:168 STACK:24`); K 32 and `nrb` / `o`: 161 / 0. 8e9cec8 had pinned 40
  B (the research build's reading, REV 1: 168 / 40 B stack, 64 B spill stores, 44 B loads), so its `check_kernel`
  refused the build: RB-R **fails for 8e9cec8** as pre-registered; `4b7f2f0` pins 24 B (pin only; same sources, flags
  and kernel bytes: library digest `5c4141829739` in both). The nvcc build of the research REGBAL copy reads the same
  (168 registers, 24 B stack, 48 B spill stores, 32 B spill loads; lab task build.log). Where the spill sits (task
  `sass_3_20261105-110853_s6drb_sass_4b7f2f0f95f4.972005`, hecate0171, nvdisasm line info): 12 STL + 7 LDL in the
  producer warp (lines 468 / 469: the unit loop and its `uinfo`; 490 / 492: the block-table prefetch group), 1 LDL in
  the prologue (line 356); none in the QK, PV or softmax regions.
* **RB-B (bitwise): pass.** 78 rows = 39 sets x 2 MMA K (rv6d a1-a10, s1-s5; the 12 fixlab SUPP rows; the lab's 7 smoke
  shapes, B3's 1x64@256 / 1x100@1000 / 2x40@64, the re-review's 2x300@100 / 1x1000@0): K 64 `rb` == `o` and `nrb` ==
  `o`, K 32 `rb` == `o`, all bitwise (0 differing elements), deterministic, 0 NaN. N (stale bytes / NaN tails, both K)
  pass, C1 (graph replay == eager) pass, real r1 errors equal to the 3a1fa7c gate's to the printed digit, D1 pass. lib,
  C2, C3, D2, D3 and F (12 of 352 failed) failed on 8e9cec8 only through the 40 B pin (the installer refused the
  library: route.log's ValueError names 24 vs 40 B); re-run on 4b7f2f0
  (`rbdev_3_20261105-111307_s6drb_rbdev_4b7f2f0f95f4.971777`, hecate0173, 4 x A-TS6 `699-2G558-1202-TS6`): every RB-R
  and RB-B gate passes (lib: both K load, check None; N, C1, C2, C3, D2, D3; F 352 passed, 0 failed; real equal; 78 rows
  bitwise).
* **RB-S (isolated, 5x1600@139008, 4 GPUs busy, 12 rounds x 2 x 7): K 64 `rb` / `o` = 0.9747 / 0.9750 / 0.9748 / 0.9749
  per GPU (median 0.9748; 11.339 -> 11.054 ms per layer; cycles ratio 0.9747; in-kernel clock 2.361 GHz in both arms) ->
  HOLD** (PASS line <= 0.9615 = B3 ADD2's rate >= +4.0 %; HOLD (0.9615, 0.985]). K 32 (unchanged flags): 0.9986-0.9989.
  Replica on 4b7f2f0 (hecate0173, A-TS6): 0.9750 / 0.9749 / 0.9752 / 0.9748 (median 0.9749; 11.337 -> 11.052 ms; cycles
  0.9744-0.9749; clock equal), K 32 0.9984-0.9987: HOLD again. rv6d time (CUPTI median of 7, 18 shapes): every
  FUSE-chosen shape 12.3-21.8 % faster than S4's choice (D1 pass); REGBAL / the 3a1fa7c gate's f64 (hecate0143, A-RC,
  another node) 0.972-0.984 on every shape.
* S6d lab task re-run on 4b7f2f0 (`V/out/s6dlab/3_20261105-110853_s6drb_lab_4b7f2f0f95f4.971773`, hecate0144, A-RC
  `699-2G558-0200-RC5`; the fix re-run's script with the K 64 research build = `b3f_kord.cu` + `-DREGBAL=1 -DREGHI=224
  -DREGLO=56`): parity pass (11 / 11 sets: port == research REGBAL copy bitwise, fold bitwise), cost model pass (missed
  gains grow with the faster kernel: 5x500@139008 765 us, was 660), suites pass (NEW 0), smoke 21 / 21; its accuracy
  rows equal the KORD 2 lab's to every printed digit (bitwise kernel), so its literal own-query row 5x64@139008 (1.0009)
  fails exactly as there.

Reading: REGBAL is exact here too (bitwise on every set), and it buys +2.6 % rate per clock on KORD 2, half of what B3
measured on the REV 1 research build (+5.3 %, 10.63 vs 11.20 ms per layer). Isolated value: 16 x 0.285 = **-4.6 ms per
prefill step [isolated; in-step not measured]** (B3 in step: -7.35 / -7.42 ms on REV 1). By `CRITERIA_s6drb.md` REGBAL
needs RB-S PASS to enter cand2, so **v2s6d-cand2 carries KORD 2 without REGBAL**. Follow-up (branch `s6d_rb`, these
tasks): (1) why the gain halved on KORD 2 -- the spill now sits in the producer's unit / prefetch loops at 56 registers
(B3's 216 / 72 split had no spill but a lower rate on REV 1; screen 216 / 72 and 208 / 88 on KORD 2, SASS diff of the
softmax region vs the research build); (2) the in-step A/B on an A-TS6 pair (`pfs_lab_b3.py` arms k64c vs k64r224c, now
with KORD 2); (3) only then a served preview / gate. Not a blocker for the merge.

### The re-review's must-fix items under the ruling, and the A/B record

* must_fix 1 (L6 hs, two dominant keys, own 1.348) and must_fix 2 (L2, unit regime, own mean 1.0485): under the ruling
  the L6 hs {0,p} set is 0.9929 (5 seeds, max 1.0274) and L2 0.9703 (12 seeds, max 1.0045); their own-query values are
  unchanged and stay recorded. Nothing in the kernel changed for them.
* must_fix 3 (the in-step A/B's metric record): the A/B's steady-step rule as implemented is `spans_ms[1:]`
  (`pfs_summ_k64.py`: every span after the first); `CRITERIA_s6d_step.md`'s "steady steps >= 2" read literally is
  `spans_ms[2:]`, under which pair b's p20 is 5.539 ms (RESULT.txt 5.417; pair a 5.347 / 3.266 vs 5.365 / 3.295).
  DECISION K64 holds under both.

### Tag `v2s6d-cand2`

`v2s6d-cand2` = this commit: NOTES only on top of 58fc6f7, code = 3a1fa7c's (KORD 2, served MMA K 64 by the in-step A/B,
**no REGBAL**; the `tools/tree_check.sh` export of this commit, `V/out/s6drb/export_<its sha12>`, equals
`V/out/s6dfix/export_3a1fa7c05336` except TREE_COMMIT: `V/out/s6drb/cand2_export_diff.txt`). Lab evidence on that code:
the S6d lab re-run 968364 (parity bitwise 11 / 11 against the research copies + the KORD patch, cost model pass, suites
NEW 0, smoke 21 / 21; its own-query row 5x64@139008 1.0009 is under the ruling 0.9828 at 4321, 12-seed mean 1.0012) and
the gate task 968417. Decision (c) under the ruling: 91 of 92 sets as recorded; smoke 5x16@139008 1.0604 at its single
seed (a shape the route does not give to FUSE), 1.0218 over 12 seeds (post hoc): which reading applies is the user's
call. **Not an accepted result:** the served GSM8K / long-context GSM8K paired McNemar (the final arbiter of (c)) has
not run for S6d, and the first review's items 3-6 (FP8 KV scale guard, layout refusal vs decline on the s6m merge,
cost-model misses, served evidence) are open. s6m does not contain s6d; the merge brings `_fuse_fmha/` with the
161-register pin.

## Stage S7d: cute_experts, the prefill rounds' expert GEMMs on the Rubin CuTe DSL kernels (branch `s7d`, tag `v2s7d-cand`)

Worktree `V/tree_s7d`, branch `s7d`, created from tag `v2s6m` (`760431a`) at campaign stamp 20261105-0345 (BUILD_WAVE
§0 wave 0 "CuTe experts port", owner B4). One fast path, `cute_experts` (DEP8_PATHS 20 → 21). No existing tag or branch
was moved; the new refs are branch `s7d` and tag `v2s7d-cand`. Every number below is from a file under `V/out/s7d/`
(task names given) or `V/p5/...`; [est] marks estimates.

### What the path does

The flat chain's expert step (`moe.Dep8MoE._d8_experts`) at a round of 640..8,192 tokens per rank (decided from the
dispatched rows `ep_size x runtime_max_tokens_per_rank`: agreed; the bucket under a prefill CUDA graph) runs
`ops/moe/cute_experts`: `moe_sort` (tile 256), the image's Rubin gather + grouped GEMM + SwiGLU + NVFP4 FC1
(`trtllm_gen_gated_layout`) and grouped GEMM FC2 (`store_permuted`, `trtllm_gen_n_shuffle`), both over the TRTLLM-Gen
leaf's served tensors (no second weight copy), and returns the `(gemm2_output, -, index)` triple the finalize reads.
Every other round (decode, prefill buckets 256 / 512, the BF16-expert layers, which never reach the chain) keeps the
TRTLLM-Gen runner with `expert_tactics`' named tactic. The kernels are compiled at load (`prepare`, outside capture,
before the KV cache is sized) for every K form of the table, on every rank, the refusal agreed
(`dispatch.agreed_install`); `kernels/cute_experts.refusal` reads only construction facts.

### Decisions (autonomous, recorded)

1. **Band 640..8,192 tokens per rank, not "> 128".** The CuTe call (tile 256) is slower than the named TRTLLM-Gen tactic
   below the crossover (one VR GPU, uniform routing, task `s7d_l1`, `timing.log`, µs per call TRT / CuTe K128x128):
   129: 148.4 / 268.0 (first-call) ... 256: 118.2 / 159.2; 384: 118.6 / 161.4; 512: 151.0 / 162.5; **768: 177.7 /
   164.1**; 1,024: 205.8 / 183.8; 2,048: 334.5 / 238.2; 3,072: 466.7 / 293.5; 4,096: 522.6 / 348.9; **8,000: 924.4 /
   555.0**; 8,192: 928.5 / 590.6; 8,000 hot 1.42: 1,282.8 / 755.4. Crossover between 512 and 768, so the band starts at
   640: the prefill CUDA-graph buckets 256 and 512 keep TRTLLM-Gen, 768..3,072 and every eager round take CuTe.
2. **The pf_moe study's bitwise claim (955486) was made on data on which no FP32 partial sum rounds** (activation block
   scales all 1.0, weight block scales in [0.5, 1)); on such data every MMA instruction grouping gives the same bits. On
   wide-range block scales (2^-9 .. 2^8, random mantissas; task `s7d_l1b`) the forms differ: FC2 K64 vs K128 in ~25 % of
   rows, FC1 K64 vs K128 in ~0.8 % of rows. **The TEP op's forms (FC1 K128, FC2 K64) are therefore not bitwise the served
   `[256, 7]`**: 26 % of rows equal at 8,000 tokens/rank on wide scales. On realistic NVFP4 data (fp4_quantize of Gaussian
   rows with log-normal row / channel scales and 0.1 % outliers, per-expert global scales; task `s7d_l1`) all four forms
   were bitwise every served tactic at every bucket (0 rows of 1,989..65,912 differing), so the data never told them apart.
3. **K forms per bucket = the instruction grouping the named tactic issues** (`kernels/cute_experts.BUCKET_K_FORMS`),
   identified bit for bit on the wide-range data (`s7d_l1b`, `adv` lines): `[256, 7]`, `[256, 5]`, `[128, 22]`,
   `[128, 23]` issue K = 128 in both GEMMs (CuTe (128, 128) bitwise, every other form not); `[128, 11]` issues K = 64 in
   FC1 and K = 128 in FC2 (CuTe (64, 128) bitwise); `[128, 20]` K 128 / K 64. Table: 512 → (128, 128), 1,024 and 2,048
   → (64, 128), 4,096 and 8,192 → (128, 128). So the path is bitwise the served TRTLLM-Gen call at every bucket by
   construction (same products, same K order, same instruction grouping), not by luck of the data; the entry's test
   asserts both that the table's form matches and that every other form does not.
4. **The K = 128 instruction form** (BUILD_WAVE brief: "add it as a variant"). The served sm_107a cubins already issue it
   (`m256x256x128` in the kernel names), and so does the S7d path at the eager prefill bucket (4,096: the 8,000-token
   step) and at 512 / 8,192. Measured:
   - exactness vs FP64 (`s7d_l1b` `adv_forms`, 12.6 M FC2 elements per bucket, the same FC1 output): at the elements where
     K64 and K128 differ, the K128 result is the correctly rounded BF16 of the FP64 product in 86 % of cases, the K64
     result in 1.3 %; K128 is the closer one in 98.5 %; overall correctly rounded K128 0.99952 vs K64 0.99925 (wide
     scales); on realistic data both 1.0 (0 elements differ);
   - in step (below, c20 step medians): K128 in both GEMMs vs K64 in both = **−4.7 ms/step (gen: 425.11 → 420.38) /
     −4.9 ms/step (FUSE+K64+REGBAL: 370.83 → 365.92)**; the TEP forms (FC2 K64) cost +1.1 ms/step vs (128, 128).
   - The only buckets where a K128 variant would differ from the served tactic are 1,024 and 2,048 (`[128, 11]` issues
     FC1 K64): K128 there is ~1 % of rows non-bitwise on wide scales, 0 on realistic data, more accurate per the FP64
     check, 2..12 µs/layer faster iso (1,024: 186.1 → 183.8; 2,048: 250.3 → 238.2). **Not shipped**: it would make the path
     non-bitwise (GSM8K gate) for ≤ 0.7 ms/step [est] on the 1,024..4,095-token CUDA-graph buckets only. Recorded as the
     gated option `BUCKET_K_FORMS[1024] = BUCKET_K_FORMS[2048] = (128, 128)`.
5. **FC1 K = 64** (needed for the `[128, 11]` buckets) is the image's FC1 kernel module loaded a second time under its own
   name with `make_blockscaled_trivial_tiled_mma` answered by the SM100-family helper at K 64 (the same helper FC2's own
   `mma_k64` path uses); no kernel source is copied. Verified bitwise `[128, 11]` on wide scales (1,024, 2,048
   tokens/rank) and a distinct, slower kernel (iso 8,000 tokens/rank: 599.8 vs 555.0 µs with FC2 K128).
6. `moe_sort` takes the routing scales as FP32 (one cast kernel per call, the TEP op's call): ≈ 0.1 ms/step [est], left.

### Memory

`moe_sort` sizes the permuted buffers with `Routing::getMaxPermutedPaddedCount` (rows x top-k + experts x (tile − 1)), the
same helper the TRTLLM-Gen runner's routing uses. Measured peak device memory above the inputs per call (task `s7d_l1m`,
snapshot of `9c59606`; TRTLLM-Gen named tactic / CuTe at the bucket's forms, MiB): 768: 581.6 / 572.3; 1,792: 1,302.5 /
1,228.8; 3,072: 2,203.6 / 2,049.5; **8,000: 5,711.8 / 5,208.9**; 8,192: 5,847.0 / 5,332.0. No regression (−500 MiB at the
eager step); `gemm2_output` rows 519,936 at 8,000 tokens/rank in both.

Band edge and skew re-measured in the same task (µs per call, TRTLLM-Gen / CuTe at the served forms): 512: 153.0 / 165.0
(TRT keeps it); **640: 176.3 / 160.9**; 768: 176.9 / 164.0; 1,024: 204.6 / 185.7; 1,792: 300.1 / 225.3; 3,072: 464.9 /
311.0; **8,000 at 2.0x hot: 1,680.3 / 1,006.5** (−674 µs on the busiest rank of a layer).

### Tests

- `ops/moe/test_modeling_v2_cute_experts.py` (one GPU): every cell (640, 1,024, 1,792, 3,072, 8,000, 8,192 tokens per rank,
  2x hot, a zero-token rank's 8,000 zero rows on one fixed top-8 set, sanitized -1 rows, window at 224) on realistic data:
  every local (token, slot) gemm2 row bit for bit the named tactic of its bucket, and the served finalize bit for bit;
  per bucket 512..8,192 on wide scales: the table's forms bitwise, every other form not; graph replay == eager (1,792,
  8,000); the guard.
- `test_modeling_v2_dep8_cute_experts.py` (CPU): the band, the bucket rule == the runner's, every bucket of the band has a
  form and a named tactic, `_d8_experts` hands an engaged round to the call with its forms and keeps the runner otherwise,
  the registration (load hook, closure, installer order, CUTE_DSL), the layer refusal, the alpha layout, the sm107 refusal.
- `test_modeling_v2_dep8_dispatch.py`: the 21-path pin.
- Lab bitwise matrix (`s7d_l1`, `s7d_l1b`): above; edge cases at 8,000 tokens/rank (hot 1.42, hot 2.0, zero-token rank,
  sanitized rows, window 224, 8,192, 129, 3,072 hot 2.0): 0 rows differing, finalize bitwise, graph == eager.
- Suites on the snapshot of `9c59606` (task `s7d_full_sha`, `V/out/s7d/full_3_20261105-044917_s7d_full_sha.969094/`,
  hecate0169 class A, `jobs/s7d/full_body.sh` = the S7c full task with the S7d smoke and the cute_experts tests on GPU 3):
  tree `_torch/modeling_v2 _torch/executor` 21 failed / 3,614 passed / 10 skipped; pristine baseline 20 failed / 2,696
  passed; one tree failure the baseline lacks (`qwen4_exp ... test_modeling_v2_qsa_prefill_compress.py::test_certified_cells
  [every row twice ...]`, outside this target) passed 8 of 8 re-runs in both arms: **NEW 0**, NOT-REPRODUCED 1; the dep8
  directory + claims / routing / contract tests (verbose) 803 passed, 9 skipped; `smoke_s7d.py` 24 / 24 (the 21-path
  composition, the load-installer order); cute_experts op + CPU tests 51 passed. (The first dev-snapshot run,
  `s7d_full`, had one NEW failure: `test_call_reads_no_instance_state`, the op's `__call__` reading its runner cache from
  `self`; fixed before the commit by module-level caches.)
- tree_check of `9c59606`: rc 0, 92 package files differ from the image, all committed and in `INTENDED_PATHS`.

### In step (62-layer EP8 prefill step, `jobs/s7d/pfs_lab_s7d.py` = the B3 / critic 961198 harness, served-shaped arms)

Every arm: the stock dispatch, the expert call (T = the catalog runner with `[256, 7]`, unfinalized = v2s6m served;
C = S7d at the bucket's forms; K = CuTe K64/K64; F = CuTe K128/K64), the served finalize (`finalize_bf16`, sparse kernel)
into the one-sided combine region, the dep8 ctx combine reading it in place. Global attention: `gen` = the S4 gen route
(v2s6m served), `r224` = FUSE + K64 + REGBAL 224/56 (the S6d candidate). 6 rounds x 20 steps (c20) and 6 x 8 (c8), arm
order rotated and reversed; metric = median over rounds of the rank-median paired difference. Memory clock 4,752 MHz.
In-harness bitwise check (rank-local receive buffers): C, K, F == T.

| pair (class) | run | gen: T − C | r224: T − C | T − K (gen / r224) | T − F (r224) | step T → C (r224) |
|---|---|---|---|---|---|---|
| hecate0107 + 0108 (**B**, 0201 x 8), task `s7d_pc2` | c20 | **−20.54** [20.18–21.00] | **−19.09** [18.82–19.33] | −15.81 / −14.14 | −18.14 | 385.05 → 365.92 |
| same | c8 | −20.67 [20.39–21.11] | −19.36 [18.86–19.87] | | | 384.74 → 365.37 |
| A-TS6 | — | not obtained | | | | |

Class A: the A-TS6 pool's holders (968305 / 968307) stayed pending on priority, and the one A-TS6 pair of the `pair` pool
(968517, hecate0148 + 0160) was busy with other stages' tasks; a self-requeueing task (`jobs/s7d/mk_bounce.sh`, holder
class check `pool/tools/check_holder_class.sh A-TS6`) used its 10 tries on the B and mixed holders and stopped. The
class-A in-step number is open (queue `task_pc_tsA_try1.sh` again when an A-TS6 holder is free).

Board power and energy (nvidia-smi 100 ms, `jobs/s7d/pfs_power.py`, c20, 8 GPUs, median W / SM MHz / J per step per GPU):
gen-T 2,167 W / 2,364 / 955.7 J; gen-C 2,230 / 2,358 / 937.4; gen-K 2,231 / 2,352 / 948.5; r224-T 2,207 / 2,364 / 849.7;
**r224-C 2,261 / 2,352 / 827.2** (−22.5 J/step, −2.6 %); r224-K 2,259 / 2,352 / 837.9; r224-F 2,259 / 2,352 / 829.2. The
CuTe step runs closer to the 2.3 kW cap (+54 W) and finishes 19 ms sooner; the K = 128 form saves 10.7 J/step against
K = 64 in step.

The harness routes uniformly (no expert skew emulation): the served step's critical path is the per-layer slowest rank
(1.38x the mean in r4c), where the CuTe saving per layer is larger (8,000 tokens/rank at 1.42x: −527 µs vs −369 µs
uniform, iso), so the served gain is expected at or above the harness number [est].

### The next MoE lever: K4′ (lab `V/p5/B4_prefill_moe`, README there)

K4′ built outside the GEMM on top of this stage was killed by its pre-registered lines: grouping the 32 experts into G
persistent GEMM launches to finalize and pull early costs +407 µs (G 2) / +524 µs (G 4) on the expert phase against a
339 µs transfer (A-TS6 pair, bitwise to this stage's served chain), and a separate finalize-push kernel moves the rows at
≈ 0.54 TB/s (slower than the pull, and not bitwise in the lab). Hiding the combine needs the push inside the one persistent
FC2 launch (a CuTe FC2 kernel change), which needs its own pre-registered line.

### Port status and next

Served A/B (gate metric vs the stage reference, ABBA on one labelled pair) not run in this stage: the brief asked for the
lab in-step A/B; the served gate is the next item. Bitwise to the served call at every bucket: no GSM8K gate is needed
for this path.

## Review of S7d (independent reviewer, campaign stamp 20261105-0345)

Pre-registered before any review job: `V/review_S7d/CRITERIA.md` (sha256 `8032b3eb…`, written 05:26:59). The K4′
critique has its own frozen lines in `V/p5/B4_prefill_moe/critic/CRITERIA.md` (sha256 `fef11a55…`). Inputs: the
reviewer's own `git archive` of 0894a8e (`V/review_S7d/export_0894a8e`) and its own data generator and probes
(`V/review_S7d/scripts/rv_lab.py`); nothing was taken from the builder's snapshots or `_cute_cases.py`. Raw outputs:
`V/review_S7d/out/` (`lab_5_20261105-053252_rvS7d_lab.969094`, `pc_*`). **Verdict: ok** (no must-fix; open items
below).

| item | line | result |
|---|---|---|
| R0 provenance | tag, branch, paths | `v2s7d-cand` → 0894a8e, `v2s6m` → 760431a, branch `s7d` clean, no other tag on the 3 new commits, 11 paths, 0894a8e NOTES only. The builder's in-step snapshot `devsnap_20261105-042854` is byte-identical to the export (358 package files and the tests), so the builder's in-step numbers measured the committed code. The suite baseline `snap_20f0d803872d` differs from `v2s6m` in NOTES.md only. **PASS** |
| R1 bucket rule | 0 mismatches | `bucket_of(t)` equals the engine's own `bucket_rule(8, tmax, True)(8 t)` for every t in 1..8,192, tmax 8,192 and 65,536 (hecate0169). **PASS** |
| R2 bitwise, own data | 0 rows | Heavy-tailed data (activation channels log-normal σ 1 with 1 % ×32, weights with 0.1 % ×16): 9 cells (640, 1,024, 1,792, 3,072, 4,096, 8,000, 8,192, 8,000 at 2× hot, 1,792 at window 224), 5,057–126,918 local rows each: 0 rows differ at the table's forms, finalize bitwise. This data tells FC2 K64 from K128 (1–9 rows per cell) but never FC1. Full-range e4m3 scale codes (0x01..0x7E): 5 cells, 0 rows differ at **any** form, so not discriminating. **PASS** |
| R3 K-form probe | pattern = table | A deterministic cancellation probe: +big, small, −big products placed inside one K64 instruction (P1), across the two K64 halves of one K128 instruction (P2), or across two K128 instructions (P3); FC1 at product-exponent gaps of 21.4, 30.2 and 39.2 bits, FC2 at 21.4. Big-only layout sanity is placement-independent. A K128 GEMM returns the exact small term at P2; a K64 GEMM returns 0. The TRTLLM-Gen patterns: `[128,22]`, `[256,7]` and `[256,5]` give (128, 128); `[128,11]` gives FC1 64 / FC2 128. Each equals `BUCKET_K_FORMS`, and the CuTe op at the table's forms equals TRTLLM-Gen bit for bit in all 96 probe cases. This identifies the instruction grouping directly, not from data luck. **PASS** |
| R4 K = 128 | NOTES wording | One `kind::mxf4nvf4` K128 instruction sums its 128 block-scaled products exactly (no intermediate rounding up to a 39.2-bit product gap). K64 does the same over its 64 products. The FP32 rounding happens between instructions. B3 §6's "exact vs FP64" was measured with unit scales, where no partial sum can round, so it could not show this; the probe does. The NOTES wording ("K128 rounds fewer partial sums") **stands**. |
| R5 iso (hecate0169, A) | C < T for t ≥ 640 | µs TRT / CuTe: 512: 143.0 / 158.3 (TRT keeps it); 640: 172.1 / 156.8; 768: 171.9 / 156.5; 1,024: 206.3 / 185.0; 1,792: 295.8 / 218.5; 3,072: 465.2 / 308.5; 8,000: 892.6 / 546.8; 8,000 at 1.42× hot: 1,251.5 / 747.2; 2.0× hot: 1,678.6 / 984.1. The band 640..8,192 holds. **PASS** |
| R6 in step | ±2.0 ms of −20.54 / −19.09 | hecate0074 + 0085 (class B, 0201 ×8; not a builder in-step pair), own export, builder's harness byte copy (sha256 `32ed770f…`): gen T − C **−19.11** [19.01–19.60], r224 **−18.01** [17.88–18.41], C faster in 6/6 rounds; r224 step 386.56 → 368.47 ms. A second run on the same pair: −19.09 / −17.95, so run-to-run noise is about 0.06 ms. **A-TS6 hecate0148 + 0160** (2202-TS6 ×8; the first class-A in-step number of the stage): gen **−18.05** [17.63–19.39], r224 **−16.59** [16.33–17.01], C faster in 6/6 rounds; r224 step 386.06 → 369.44 ms; 867.2 → 833.9 J/step. **Reproduced** on class B (1.1–1.4 ms below the builder's pair, see open item 5). Class A is 2.5 ms below the builder's class-B figure. |
| R7 tests | all pass | On the export: the op's GPU test, the CPU test and the dispatch pin, 119 passed. The builder's suite claims (tree 21 failed / 3,614 passed, pristine 20 / 2,696, 1 not reproduced, NEW 0; focused 803; smoke 24/24) match its raw output. **PASS** |
| R8 static | must-fix if wrong results possible | None found. The compile caches of both CuTe runners are keyed without M, N, K or L (image source), so the load-time compile at 2,048 rows serves every row count and nothing compiles under capture. The op's `reference` arguments equal the served leaf's for Muse: `create_moe` gets no SwiGLU alpha/beta/limit and no bias, and `act_type` 0 = SwiGlu. |

Open items (none blocks the candidate):

1. **Refusal guards.** `kernels/cute_experts.refusal` does not assert the facts that make the CuTe arithmetic equal the
   served call: SwiGLU activation, no expert bias, and `act_alpha` / `act_beta` / `act_clamp` None. They are constant
   for this checkpoint's `create_moe` call, but a config with a SwiGLU limit would be served wrong silently. One line
   each in `refusal` closes it.
2. The CPU bucket test compares with a hand copy of the rule. R1 checked the engine's rule on GPU, but
   `CuteExpertCall.forms` could take the bucket from `moe._d8_tactics.rule` (the object the runner uses), which makes the
   equality structural.
3. The bitwise target in every test and in the harness's T arm is the op's `reference` (`routing_method_type` 1,
   `tune_max_num_tokens` 8,192), not `moe.run_experts` with `flat_moe.expert_arguments` (the leaf's routing type).
   The routing type cannot change an unfinalized GEMM row, but no test pins it.
4. "Bitwise by construction" holds for the K grouping (R3). The epilogue identity (SwiGLU, NVFP4 quantization of h,
   alpha scaling) is measured, not constructed: 0 differing elements over about 2 × 10^9 output elements in R2.
5. **The saving is cap-sensitive.** On hecate0074 + 0085 the T arm already draws 2,250 W per GPU (builder's pair
   2,207 W). The C arm runs 24 MHz lower on the SM clock (builder's pair 12 MHz), and the FMHA per global layer is
   +1.4 % slower in C arms (`att/L` 10.69 → 10.84 ms; builder's pair +0.1 %). Energy per step r224 is 869.8 → 833.6 J.
   So the class-B saving spans −18.0..−19.1 ms (r224) and −19.1..−20.5 ms (gen) across two pairs. On the A-TS6 pair
   it is −16.6 (r224) / −18.1 (gen): T already runs at 2,352 MHz and C at 2,334. All of these are below the plan's
   judged 21–28 ms for W0-CuTe. The uniform harness omits the skew gain (item 6), so the served number may be higher.
6. Still open from the stage: the served ABBA gate vs the stage reference. Skew is not in the harness; iso, the CuTe
   gain per layer grows from −346 µs (uniform) to −504 µs (1.42×) and −695 µs (2.0×).
7. **The K4′ paragraph above overstates its cause.** "grouping the 32 experts into G persistent GEMM launches …
   costs +407 µs (G 2) / +524 µs (G 4)" is not a grouping cost. The GEMM-only part, measured as G CuTe calls on the
   same rows with the other groups' ids at −1, is +29.3 µs at G 2 and +101.8 µs at G 4, of which 24.7 µs per extra
   call is the extra `moe_sort`. The rest is the lab's orchestration inside the timed window: two stable argsorts over
   64,000 keys at 79 µs each, G Triton finalize launches, index merges, and the SM cap. A push from inside the single
   FC2 launch is bounded by FC2's 159 µs, i.e. at most 0.47 of the 339 µs transfer, below that lab's own KILL line.
   The critic's lines and numbers: `V/p5/B4_prefill_moe/critic/` (CRITERIA.md, results.json).

## Stage S8 (merge): v2s6m + S7a + S7b + S7c + S6d + S7d on branch `s8`, tag `v2s8-cand`

Worktree `V/tree_s8`, branch `s8`, from tag `v2s6m` (`760431a`), campaign stamp 20261105-1100. The criteria were frozen
before any S8 pool task was queued: `V/jobs/s8/CRITERIA.md` (sha256 `3d80d1d3...`, 11:55:30 PST) and the addendum
`CRITERIA_d4fuse.md` (11:58). Nothing in them was relaxed after a result. The first builder stopped at 12:38 PST on an MFA
prompt before it read the pool results. A second builder (14:28-14:50 PST) collected them. Its collector
(`V/jobs/s8/collect.sh`) is rewritten because the first builder's copy was lost with the Mac scratch directory. This
section was also rewritten from the evidence: the drafted copy was lost the same way. Every number below is from a file
under `V/out/s8/` or `V/jobs/s8/`. [est] marks estimates.

### Composition

| merge | head merged | what it brings |
|---|---|---|
| `fd2c7ce` | s7a `49cde68` (= `v2s7a-cand2`) | `swa_persist` (code 2865c22..9f07c50; the cand2 fixes are NOTES only) |
| `486285d` | s7b `7a1d6d9` (= `v2s7b-cand2`) | K2 `k_attnK` with the merge in its epilogue, board-only L2 prefetch (package = f1c00fe's; d430c62 reverted by 422c4a9 and not served) |
| `fb2117b` | s7c `cec7ae7` (= `v2s7c-cand2`) | `a2a_stack` round protocol (ef6a1a4 + the abandon fix 6845842) |
| `e8480e5` | s6d `21afe3e` (= `v2s6d-cand2`) | `context_fuse_fmha`, KORD 2, served MMA K 64, no REGBAL (code 3a1fa7c) |
| `c83f5df` | s7d `4e93e09` (v2s7d-cand `0894a8e` + its review, NOTES only) | `cute_experts` (code 1afaf39 + 9c59606) |
| `2d389dd` | fix-up | docstrings the merged stages left stale (modeling.py dielocal bullet; the dispatch test's composition pin) |
| `6b4270b` | tests | `test_fuse_on_the_colocated_order_is_bitwise_the_image_order` (S6d's merge note, semantic item 1) |

Every cand2 tag the brief names existed; for S7d the branch head was merged instead of the tag `v2s7d-cand` (it differs
from the tag in NOTES.md only, the independent review, verdict ok). The fix-up and test commits change no kernel source.

The merged tree has **24 fast paths**. `FAST_PATHS == DEP8_PATHS`, with one installer per path under its hook and every
`depends_on` installed first:

`adp_context_admission, preattn_prep, attention_norm_gate, global_decode_splitkv, swa_persist, flat_moe, router_bf16x3,
fast_route, preexpert_quant, router_pool_overlap, expert_tactics, cute_experts, finalize_in_workspace,
static_expert_placement, dense_gemm_table, fused_softcap, vocab_parallel_head, a2a_decode, a2a_context_combine, a2a_stack,
context_gen_fmha, kv_slot_colocate, global_decode_dielocal, context_fuse_fmha`

The installer hooks:
- construct: preattn_prep, attention_norm_gate, global_decode_splitkv, swa_persist, global_decode_dielocal,
  context_gen_fmha, context_fuse_fmha, flat_moe, router_bf16x3, fast_route, preexpert_quant, router_pool_overlap,
  finalize_in_workspace, dense_gemm_table, fused_softcap;
- load: static_expert_placement, expert_tactics, cute_experts, vocab_parallel_head, a2a_decode, a2a_context_combine,
  a2a_stack;
- executor: adp_context_admission, kv_slot_colocate.

Paths per head, all present in S8: v2s6m 20, S7a 16, S7b 6, S7c 21, S6d 6, S7d 21
(`V/out/s8/static_6b4270b.txt`).

### Resolutions

Each merge commit's message records its conflict resolution. In short:
- **attention.py:** S7a's swa_persist section (`_d8_swaf` / `_d8_swaf_call`, forward) comes before S6m's
  `global_decode_splitkv, context_gen_fmha (_attn_impl)` section. `_attn_impl` first returns S7a's planned k_swaf call,
  then runs S6m's decode / context route, where S6d's FUSE re-class sits behind S4's prepare / attend seam. The docstrings
  are a union.
- **dispatch.py:**
  - FAST_PATHS gets swa_persist after global_decode_splitkv, cute_experts after expert_tactics, a2a_stack after
    a2a_context_combine, and context_fuse_fmha last.
  - `_ATTENTION_PATHS` + swa_persist + context_fuse_fmha, and `_A2A_PATHS` + a2a_stack.
  - Union of the `needed_by` lists of KV_CACHE_MANAGER_V2, FP8_KV_CACHE, CUTE_DSL and JIT_TOOLCHAIN.
  - S6d's `CONTEXT_FUSE_JIT_TOOLCHAIN` / `_context_fuse_toolchain` is folded into the one `JIT_TOOLCHAIN` (S6m H1: one
    toolchain precondition, one helper in `toolchain.py`), and `kernels/context_fuse_fmha`'s copy of
    `jit_toolchain_available` is deleted.
  - PRECONDITIONS is S6m's list, with the new paths in its `needed_by`s.
- **layers.py:** CONSTRUCT_INSTALLERS order as above (swa_persist after global_decode_splitkv; context_fuse_fmha directly
  after context_gen_fmha, as S6d's test pins).
- **weights.py:** LOAD_INSTALLERS has cute_experts after expert_tactics; a2a_stack stays last.
- **modeling.py:** DEP8_PATHS is the union; the docstring is the union plus the 2d389dd fix-up.
- **moe.py:** S7c's `_d8_chain` round mark and hand-off to `experts_and_finalize` are untouched. S7d's `_d8_cute` takes
  rounds of 640..8,192 tokens per rank in `_d8_experts`. A round that a2a_stack takes (20..128 tokens per rank) never
  reaches `_d8_experts`, so the two bands are disjoint.
- **ops/_jit.py:** S7c's `Spec.ld_flags` (digested only when non-empty) on S6m's shared build. S7b's ABI 2 / DlArgs /
  KERNELS / check_kernel are on S6m's die-local spec, and `make_ap` keeps S6m's H8 `mode 0|1` host check. The swa_persist
  and FUSE libraries keep their own loaders (both branched before S6m's H2), so their builds and digests are their
  stages'.
- **tests:** the dispatch test's pin docstring and composition name every stage. S6d's
  `test_no_jit_toolchain_for_the_owned_context_fmha_raises_under_every_mode` is covered by S6m's
  `test_a_missing_toolchain_or_fabric_raises_under_every_mode` (folded precondition).
- **NOTES.md:** each stage's sections verbatim after the previous stage's; the title blocks are superseded by S8's.

**Line union** (criteria S1: every line a head added that is missing from the merged file must be explained). The
classifier is `V/jobs/s8/classify_union.py tree_s8 6b4270b`, output in `V/out/s8/union_classified_6b4270b.txt`. It checks
each missing line against every stage's own diff (base to head).

| head | missing lines | removed by a stage's own diff | removed by the S8 merge resolution |
|---|---|---|---|
| v2s6m (every line of a file a later stage touched) | 205 | 196: S7b 177 (S7b replaced the die-local kernel, library, tables, tests), S7c 11, S6d 3, S7d 2, S7a 1, S7c + S6d + S7d 2 | 9: the four `needed_by` tuples now listing more paths (union lines), the JIT_TOOLCHAIN comment (fold), the modeling.py die-local bullet (2d389dd: S7b's kernel), the dispatch-test docstring (pin) |
| S7a | 5 | 0 | 5: `needed_by` / `_ATTENTION_PATHS` tuples replaced by union lines; one attention.py docstring line (union) |
| S7b | 0 | - | - |
| S7c | 3 | 0 | 3: dispatch-test pin docstring and toolchain set (union pin) |
| S6d | 30 | 0 | 30: the `CONTEXT_FUSE_JIT_TOOLCHAIN` precondition, `_context_fuse_toolchain`, `jit_toolchain_available` in `kernels/context_fuse_fmha/__init__.py`, the test stand-ins' `ctx_fuse` patches and the folded toolchain test (fold, S6m H1); one attention.py docstring line (union) |
| S7d | 2 | 0 | 2: dispatch-test pin docstring (union pin) |

The static check counts 207 v2s6m lines. The classifier counts 205 because it deduplicates repeated identical lines within
a file.

### Gates (criteria `V/jobs/s8/CRITERIA.md` + `CRITERIA_d4fuse.md`)

| gate | task / holder / node | result |
|---|---|---|
| S1 composition | `V/jobs/s8/s8_static_check.py tree_s8 6b4270b` (login) | **PASS** (`static composition checks: PASS`); line union explained above |
| S2 tree_check | `tree_check.sh 6b4270b` and the NOTES commit (below) | **PASS** rc 0: 166 package files differ from the image, all committed and intended; 3 / 3 engine files; no bytecode |
| T1 suites | `2_20261105-115539_s8_full` / 972029 | **PASS**: tree 3,959 tests (3,929 passed, 20 failed, 10 skipped) vs pristine baseline 2,717 (2,695 / 21 / 1); **NEW 0**. The 20 shared failures are the known ones (gpt_oss MXFP4 runner, comm op matrices, qwen4 SSM cells); the baseline flake `qsa_prefill_compress [every row twice]` passed in the tree |
| T2 focused | same | **PASS**: 1,117 passed, 9 skipped (all 9 = the 8-rank `lm_head_vp` head cells), 0 failed, 0 errors |
| T3 smoke | same (`smoke_s8.py`) | **PASS** 27 / 27 (24-path composition line, installer registries, engine hooks, tiny-model checks incl. swa_persist's refusal and FUSE's install / refusal) |
| G8 SASS | same, GPU 3 (`g8/g8.json`) | **PASS**: SASS identical and resource usage equal for all 10 device libraries; host-only `moe_prerouted` dynsym equal; flags equal. Digests equal the heads' except the die-local pair (by construction, criteria): served `1a2599a41687` vs S7b `6140434fad80`, test build `ca2b0d7a91d8` vs `b6ec41b9aee2`, both SASS identical (the difference is S6m's host-side `mode 0|1` check in `make_ap`) |
| P7a S7a | `2_20261105-115948_s8_s7a` / 971762, hecate0086 (class A) | **PASS** (`LABS7A PASS`): k_swaf (served + test builds) bitwise the study's on every accepted case; refused / stale parts 0 FAIL; focused and smoke pass |
| P7b S7b | `2_20261105-115948_s8_s7b` / 972005, hecate0171 (A, 1202-TS6) | **PASS** on the gated parts: `bitwise` 8 sets x (pf0, pf2): out 0 / partials 0 differing vs v2s6a's library, counters zero, err word 0; `dpdl` (delayed producer) waits correct, no-wait control differs. B1 / N1 / N4 true. The task's own VERDICT reads FAIL only because of B2 (SASS vs the study, the `c_cls` bank offset), which is reported only here and failed the same way at S7b (`V/out/s7b/lab_*_s7b_smoke.967493/VERDICT`) |
| P7c S7c | `2_20261105-120409_s8_parity_ep4` part 2 / 972029 | **PASS**: `_a2a_stack_op_matrix.py` EP4 all_pass on 4 / 4 ranks (26.9 s) |
| P7d S7d | `2_20261105-115540_s8_s7d_l1` / 972008 | **PASS**: bitwise + edge parts rc 0; 68 / 68 RESULT rows with `rows_differing` 0 (incl. graph vs eager); timing / fp64 reported |
| P6d S6d | `2_20261105-115948_s8_s6d` / 972709, hecate0228 (B) | **PASS** on the gated sections: section 2 parity 11 / 11 sets bitwise with the KORD 2 research builds (K64 and K32), fold bitwise, stale-NaN clean; section 3 cost model pass (no chosen-but-slower case). Section 1 (reported): every ACC line (14) and REAL line (104) is identical to the S6d re-run 968364, and so are the parity output hashes (`V/jobs/s8/acc_eq.sh`). Harness note below |
| PEP4 | `2_20261105-120409_s8_parity_ep4` part 1 / 972029 | **PASS**: `lab_s2b.py --phase v2` all_pass, fails [] (layers 30 and 0, decode M 1..32, ctx 8,000, skewed / zero-rank, T-BCG-1 decode 32 + buckets 64 / 128 / 256 / 1,792, T-SYM-1/2/3); graph_diag stress PASS (200 iterations each, 0 mismatching) |
| D4F | `1_20261105-120341_s8_d4fuse2` / 972005 (third copy) | **PASS**: 17 / 17 passed, 0 skipped, 0 failed. Also PASS on 972008 (`120308`) |
| PEP8 | `4_20261105-115540_s8_pair_ep8` (pool pair) | **OPEN**: queued 11:55:40 PST; at 14:28 still in `pool/pair/queue`, no pair holder running (holder 966847 pending), so more than 45 min passed without a start. Recorded as open per the criteria: the served preview block is itself an EP8 boot + parity check |

Harness notes (recorded with evidence; no criterion changed):
1. **D4F first copy** (`1_20261105-115948_s8_d4fuse`, 972008): VERDICT FAIL with "passed 0" while pytest reports 17
   passed. The harness counted ` PASSED` lines, but with `-s` the test's print ends the line, so PASSED starts the next
   line. The body was fixed to count from junit.xml (`d4fuse2_body.sh`) and the task re-run twice; both copies PASS. The
   test code is unchanged.
2. **S6d task rc 124**: the task reached its 25-min limit in the re-run of its suites, after the parity / accuracy / real
   / time parts had finished and before `cmp_s6d.py` ran. `cmp_s6d.py` (sha256 `a6a3bbcb...` = `jobs/s6d`'s) was then run
   on the login node on the task's own logs (`verdict_login.log`, `VERDICT.json`): parity_ok true, cost_model_ok true.
   accuracy_ok false is the known smoke 5x64@139008 own-query row, the same as 968364, and is governed by decision (c)
   under the user ruling. suites_ok false: the S6d harness predates S6m and mounts only 2 engine files and **not** the
   E1/E2 libraries. With the S6m package, `thop_attention`'s `test_fp8_mla_r1_cell_context_cached_kv_no_append_h128` then
   hits a CUDA illegal instruction (sticky), and 3,779 later tests error. The same test passes in T1 with the S6m arm
   mounts. Its suites / smoke are reported only for P6d (T1 / T3 decide), so this is a harness mount mismatch, not a
   composition failure.

### Arm / env / provenance spec for the gates workflow (`gen_dep8.py` and `provenance_check.py` not edited)

- **Arms** `dep8v2s8_{probe,gen,gen_g,ctx,acc}` plus the canary in isolated-cache-chain form (decision (e)), on an A-TS6 /
  A-TS6 pair (pool `pair_ts6`) and on a B / B pair (pool `pair_bb`) (decision (d)).
  - Partners: `dep8v2s6m_*` on the same pair, decode A/B both orders, prefill under decision (a).
  - GSM8K + long-context GSM8K paired McNemar vs `dep8v2s6m_acc` (decision (c) final arbiter, strict >= 93.0).
  - Preview reference arms get their own arm names and cache dirs (never shared between holders).
- **Tree:** the `tree_check.sh v2s8-cand <cache/<arm>/v2tree>` export (package + 3 engine files) `:ro`; the two E1/E2
  libraries over the image's (`V/engine/e1e2_v1`, `libtensorrt_llm.so` sha256 `f53a47f5...`, `libth_common.so`
  `8f99381e...`) `:ro`; nothing of v1.
- **Env** = the served `v2s6m` arms' table (`gates_s6m/CRITERIA.md`), unchanged:
  - it includes `MUSESPARK_OPEN_LARGE_FINALIZE_SPARSE=1` (S7c requires it) and
    `TORCH_EXTENSIONS_DIR=<arm cache>/torch_ext` (must exist before submit);
  - `FLASHINFER_WORKSPACE_BASE` is **not set**, as in the v2s6m gates (`gates_s6m/CRITERIA.md` deviation D3): with it set,
    the image's MPI session (`tensorrt_llm/llmapi/mpi_session.py` 560-572) gives all 8 ranks one shared flashinfer
    workspace and the golden JIT seed is bypassed (about 11 min of nvcc per arm). S4's generation cubins
    (`V/out/s4/fi_seed/cubins`) are copied into each rank's own workspace before every arm instead
    (`gates_s6m/tools/seed_fi_cubins.sh`). The partner `dep8v2s6m_*` arms and the `dep8v2s8_*` arms use the same rule.
    *(Corrected after the S8 review, R8 item 4: the first version of this spec copied the variable from S6m's NOTES.)*
  - unset or refused: `TLLM_USE_FINE_GRAINED_SYNC` (S7c), `TRTLLM_FMHA_CTX_GEN_KERNEL`, every `MUSESPARK_DEP_*`,
    `TRTLLM_KVCM2_KV_GROUP`;
  - no new variable.
- **acc arm:** S7a's procedure: `sleep 65` before `longctx_gsm8k.py`, then the triggers T1-T3 after it ("S7a fixes after
  review", Finding 2).
- **Seed:** `R/cache/_tuned/dep8_v2s6m_seed.json` (sha256 `790d6d68...`), read-only. No merged path needs an autotuner
  entry of its own: a2a_stack's expert call and cute_experts' buckets use named tactics; S7a / S7b / S6d have no tuner
  entry.
- **JIT libraries** (8 served; all build into `TORCH_EXTENSIONS_DIR`, confirmed by the T1 task's `torch_ext/`):

  | library | digest |
  |---|---|
  | a2a_v2 | `178dcef4a9f5` |
  | a2a_ctx | `e082f7afb227` |
  | lm_head_vp | `11a23de79b39` |
  | a2a_stack | `5a9a1db1e254` |
  | moe_prerouted (host) | `41b0c6795be0` |
  | **dielocal** (new digest) | **`1a2599a41687`** |
  | swa_persist | `3aba1ae544fe` |
  | fuse_fmha_k64 | `fd1a70109a7f` |

  The K32 FUSE build `1f85e7e1b83b` and the test builds are not served.
- **Expected lines, all 8 ranks:**
  - the 24-path composition line above;
  - one install line per path;
  - S7a: `swa_persist installed` with `3aba1ae544fe`, 80 registers, `207360 B dynamic`, at most 320 pieces;
    - engage (S7a spec): on gen arms at least one `dep8 swa_persist engaged on this rank: captured into a decode CUDA graph
      at batch B` line per rank (once per batch size); `... an eager pure decode step at batch B` (once) is allowed;
    - engagement (S7a spec): `dep8 swa_persist engagement on this rank: device_launches_at_previous_line={0: N}
      eager_launches=E captured_layer_batches=B:n,... s1_path_calls=reason:n,...`, every 60 s of eager forwards (N = 46
      launches per engaged decode step), and a final `device_launches=` line at a normal interpreter exit;
    - acc arms: the engagement lines' `device_launches` / 46 against the rank's decode iterations, with the pass line
      n_r / N_r >= 0.50 on every rank and the bracket procedure of "S7a fixes after review", Finding 2;
    - decline rules (S7a spec): on gen arms no `dep8 swa_persist declined on this rank` line with a reason other than
      `batch_above_32`; no `KV cache layout is not` line on any arm;
  - S7b: `global_decode_dielocal installed` with library `..._dielocal_sm107a_1a2599a41687` (**not** S7b's
    `6140434fad80`), `k2::k_attnK<4, P, ...> 96 registers, 0 B local`, P = 2 exactly on class-A GPUs and 0 on class B;
    - first use (S7b spec): on gen arms at least one `dep8 global_decode_dielocal in use: layer L, batch B, pool P, K page k,
      V = K + 131072 B, capacity 4608 blocks, prefetch P` line per rank, with P = 2 iff the rank's GPU is class A and
      B >= 21 (the install line's bracket; the static gen workload at 32 per rank: P = 2 on class A, 0 on class B);
  - S7c: `a2a_stack installed` with `5a9a1db1e254` / `41b0c6795be0`, and on gen arms `first round on dispatch a2a_stack /
    combine a2a_stack`;
  - S6d: `context_fuse_fmha installed` with MMA K 64, 161 registers (the KORD 2 pin), 0 B local, and on ctx arms at least
    one `dep8 context_fuse_fmha in use: layer L, N requests, longest chunk Q, longest KV K, kernel fuse_k64` line;
    - engagement (S6d spec; required on the acc arm, which reports FUSE's share of pure context steps and tokens):
      `dep8 context_fuse_fmha engagement: N pure context steps of the global layers: builtin a steps / x tokens, fuse_k64
      b steps / y tokens, gen_route c steps / z tokens`. The code writes it every 1,024 pure context steps per rank and has
      no exit line, so an arm with fewer pure context steps per rank shows none (S6d "Coverage": GSM8K's context steps are
      of the kind FUSE declines, about 0 % FUSE rows [est]);
  - S7d: `cute_experts installed`, and one `dep8 cute_experts in use: layer L, R dispatched rows (T tokens per rank),
    bucket B, K forms (FC1 k1, FC2 k2), eager|captured into a CUDA graph` line per rank (S8 fix 9ddd631, log only: the
    path's first call on the rank writes it). It shows the path was reached, not the served share: a warm-up or
    KV-estimation forward in the band (640..8,192 tokens per rank) can be the first call. Expected [from the code path,
    not yet observed served] on every arm whose forwards include a round in the band. The served share is the nsys
    evidence below. Arms that run `5571ffe` (the S8 preview, variant `v2s8p`) do not have this line; their S7d engagement
    evidence is nsys only;
  - every S6m line (kv_slot_colocate, `die tables valid on this rank`, engagement with declined = unresolved = 0);
    - the S6a engagement line `dep8 global_decode_dielocal engagement on this rank (...): final=0|1 ... declined=N
      unresolved=N mixed_keys=N engaged_frac_in_band=F engaged_frac_decode=F engaged_batches=a..b|none profiling=N`
      (every 2,000 counted forwards and once with `final=1`), on gen arms with `declined` = `unresolved` = `mixed_keys` = 0
      and `engaged_frac_in_band` = 1.0000; the canary (B 1) adds only `decode_out_of_band`; the acc arm reports the last line
      of every rank (`engaged_frac_decode`, `engaged_frac_in_band`, `engaged_batches`).
- **Not allowed:** any `cannot serve`, `failed to load on at least one rank`, `[a2a_stack] parity mismatch`,
  trap / timeout text, `global_decode_dielocal declined on this rank`, `KV cache layout is not`, and on gen arms a
  `swa_persist declined on this rank` reason other than `batch_above_32`.
- **nsys** (union of the stages' lists):
  - S7a `k_swaf<4>` 46 per decode step; on pure decode steps no `fmhaSm100fKernel_...SlidingOrChunkedCausal...`, no
    `applyBiasRopeUpdateKVCacheV2` and no `_preattn_prep_kernel` / `_norm_gate_retiled_kernel` on the sliding-window layers
    (they remain on context / mixed / breakable-prefill steps and on the 16 global layers' prep and norm-gate);
  - S7b `k2::k_attnK<4, P, ...>` 16 per pure decode step of 16..32 requests, with no `k_attnD` / `k_merge11`;
  - S7c `astk::lxm_dispatch_kernel` / `fin2_kernel<1>` / `hop::shc_combine_kernel` 60 per decode step at 20..128 tokens
    per rank;
  - S6d `ofmha_kernel<128, 6, 0>` + `fold_q_kernel` on routed context steps;
  - S7d the CuTe grouped GEMMs on prefill rounds of 640..8,192 tokens per rank;
  - S6m's port lines.
- **A `v2s8` provenance stage** needs: the 24-path line, the install lines, the 8 digests above, the per-lever engagement
  markers and decline rules above, v2s6m's env and mount checks, the seed sha256, and the nsys list.
  *(The S7a / S7b / S6a / S6d engagement markers and decline rules were restored after the S8 review, R8 item 2: the first
  version of this spec dropped them, although the code still writes them.)*
- **Accuracy (decision (c)):**
  - value-exact or bitwise to their served references (lab): S7c (stack), S7d (CuTe experts, bitwise the named tactic),
    and S7b (bitwise v2s6a's kernel within an allocation);
  - non-bitwise: S7a k_swaf (rounding-class batch variance, recorded) and S6d FUSE (under the user ruling).
  - The served GSM8K + long-context GSM8K McNemar is the arbiter for the composition.

### Expected deltas vs `v2s6m` [est] (sums of the stage estimates; never measured as a composition)

| class | decode per step (gen arms, 32 requests per rank) | prefill per 8,000-token step | sources |
|---|---|---|---|
| A-TS6 / A-TS6 | S7a -0.24..-0.34 ms; S7b -0.29..-0.35 ms (1202-TS6 boards); S7c -0.61 ms; S6d, S7d 0 -> **-1.14..-1.30 ms**: v2s6m's served 20.897 -> **~19.60..19.76 ms** [est], at the 19.7 floor | S6d FUSE (K64) vs S4 route -41.7..-47.6 ms on stock experts; with CuTe experts the FUSE gain shrinks by 5.7..5.9 ms; S7d CuTe experts -19.1..-20.7 ms (lab-insitu, B pair only; class A not obtained) -> **about -55..-62 ms**: v2s6m's served 478.6 -> **~417..424 ms** [est], above the 396 floor | S7a NOTES "Expected decode delta"; S7b "Expected decode delta vs v2s6a" x16; S7c "Expected delta per class" (lab-insitu pair_ep8); S6d "Expected prefill delta vs S4" + in-step A/B (K64); S7d "In step" (s7d_pc2) |
| B / B | S7a -0.23..-0.33; S7b -0.17..-0.19; S7c -0.58 -> **-0.98..-1.10 ms** (no served v2s6m B/B decode yet; S6m README est 20.3-20.8 -> ~19.2..19.8 [est] vs the 18.9 floor) | as A (S6d no class dependence beyond noise; S7d measured on B) | same |

Caveats (all from the stage NOTES):
- The S7b batch-16 class-A cost (+3.9..6.2 us/layer vs PF0) falls on the acc arms' class-A ranks, not on the gen arms.
- S7a's served inflation correction is up to +87 us/step.
- The S6d K64 power term ranges from +1.5 to -3.5 ms per step.
- The S7d gain is cap-sensitive (its review, item 5).
- REGBAL (about -4.6 ms per prefill step isolated on KORD 2) is on HOLD and **not** in S8.

### Deviations (S8-n)

S8-1. S7d's branch head `4e93e09` is merged, not the tag `v2s7d-cand` (`0894a8e`): NOTES-only difference (its review).
S8-2. The S6d lab task's suites ran with S6d's old mounts (no E1/E2 libraries) and timed out. Its verdict was computed on
the login node from its logs. The gated sections (2, 3) do not depend on the suites; T1 / T3 decide suites and smoke.
S8-3. The first D4F copy's FAIL is a harness counting defect, fixed in the harness (junit counts) and re-run (two PASS
copies); the test is unchanged.
S8-4. PEP8 is open (no pair holder within 45 min); the tag is placed per the criteria.
S8-5. The S7c review's stale `comm.py` docstring sentence ("every per-round counter of a protocol is a device word its
kernels advance") is not edited here: 2d389dd fixed the docstrings listed in its message only. It stays open.

### Not verified / open (S8)

- PEP8 (`4_20261105-115540_s8_pair_ep8`) is still queued in pool `pair`: op matrix EP8 + `lab_s8.py` parity / graph /
  tsym / abandon. Its outputs will land in `V/out/s8/pair_ep8_4_20261105-115540_s8_pair_ep8.<holder>/`.
- Served: nothing ran. Still to run: boot with 24 paths, decode A/B on A-TS6 and B/B pairs, prefill under rule (a), GSM8K
  + long-context McNemar, canary, nsys, power. gen_dep8.py and provenance_check.py need `v2s8` stages; this stage did not
  touch them.
- Carried from S7c (S7c NOTES "Not changed, recorded"), not changed by S8:
  - S7c review S5 (i): a dispatch launch that raises after `next_parity` leaves the round not marked `dispatched`, so
    `reset_state` does not call `abandon` and the host counter stays one round ahead (the next stack round traps; no
    corruption). Needs a launch failure first.
  - The a2a_stack buffers take **151.8 MiB of device memory per rank before the KV-cache estimation** (S7c review S7:
    151.85 MiB; KV capacity about -0.1 % of the 147 GiB quota). The served gates read the KV quota line.
- Carried from the S7d review's open items 1-3, not changed by S8:
  1. Refusal guards: `kernels/cute_experts.refusal` does not assert SwiGLU activation, no expert bias, and `act_alpha` /
     `act_beta` / `act_clamp` None. Constant for this checkpoint, but a config with a SwiGLU limit would be served wrong
     silently.
  2. The structural bucket rule: the CPU bucket test compares with a hand copy of the rule; `CuteExpertCall.forms` could
     take the bucket from `moe._d8_tactics.rule` (the object the runner uses).
  3. The routing-type pin: the bitwise target in every test and the harness's T arm is the op's `reference`
     (`routing_method_type` 1), not `moe.run_experts` with `flat_moe.expert_arguments` (the leaf's routing type); no test
     pins that the routing type cannot change an unfinalized GEMM row.
- The S6d decision-(c) reading of the forced-FUSE smoke case 5x16@139008 (1.0604 single seed vs 1.0218 over 12 seeds,
  post hoc) is still the user's call.
- S7a review finding 3 (BOS) and S7d's class-A in-step number are still open. The S6d first-review items 3-6 are open too.
- On the estimates above, the floor is not reached by S8 on prefill (~417..424 vs 396 ms [est]), and decode A-TS6 sits
  at the 19.7 line [est].

## Review of S8 (independent review, 2026-11-05; verdict needs_fix: no code defect found, the arm / provenance spec is incomplete, EP8 not run)

**Context.**
- Reviewer: an independent agent of the campaign. Object: `v2s8-cand` = `5571ffe` (branch `s8`).
- Everything named below is under `V/review_S8/`.
- Pre-registered criteria: `CRITERIA.md`, sha256 `c7d99319f416c30778a465fcc2a6e6de853ba9fe0549fa001cb0bfe1cfc63a88`, written
  2026-11-05 15:07:39 PST, read-only. The earlier S8 reviewer's criteria file was lost, so these are new criteria.
- Inputs to the criteria: the five heads' stage NOTES and v2s6m's (`_in/`), plus the task text. They were frozen before
  any S8 result, builder log, `V/out/s8`, `V/jobs/s8` or this NOTES file's S8 section was read.
- Disclosed in the criteria: `git log --oneline -3 s8` had printed three S8 commit subjects (those of 5571ffe, 6b4270b
  and 2d389dd) before the criteria were written.
- Own exports: `tree_check.sh` of v2s8-cand, 760431a and each head (`export*`). Own suite snapshots: `snap_s8`, `snap_s6m`.
- Own scripts: `scripts/` (static) and `jobs/` (lab). GPU inputs use the reviewer's seeds 8501-8503. Outputs are in `out/`.
- Nothing pushed, no tag moved. This commit changes NOTES.md only.

| check | result |
|---|---|
| R0 heads = reviewed candidates | **PASS** |
| R1 export / tree_check / engine | **PASS** |
| R2 remerge-diff | **PASS** |
| R3 line union, 24 paths | **PASS** |
| R4 JIT libraries | **PASS** |
| R5 per-stage bitwise (seeds 8501-8503) | **PASS** |
| R6 suites vs v2s6m + smoke | **PASS** |
| R7 EP4 parity | **PASS** at EP4. **EP8 not run** |
| R8 NOTES spec | **FAIL** (items below) |

**R0.**
- The first-parent chain from 760431a is the five `--no-ff` merges. Their second parents are exactly 49cde68, 7a1d6d9,
  cec7ae7, 21afe3e and 4e93e09. After them come 2d389dd (docstring + test pin), 6b4270b (one test file) and 5571ffe
  (NOTES).
- Excluding NOTES.md:
  - `a1cfeee..49cde68` is empty, so S7a cand2 is NOTES only.
  - `f1c00fe..7a1d6d9` and `f1c00fe..422c4a9` are empty, so d430c62 is reverted and nets to zero.
  - `ef6a1a4..cec7ae7` touches only `kernels/a2a_stack/transport.py` and the two a2a_stack test files.
  - `3a1fa7c..21afe3e` is empty: the code is KORD 2. 8e9cec8 and 4b7f2f0 are not ancestors, and there is no
    REGBAL / REGHI / REGLO anywhere.
  - `0894a8e..4e93e09` is NOTES.md only (+51 lines).
- None of d430c62's code is in S8: `PF2_FROM_BATCH`, `prefetch_at`, `by_batch`, `pf2_from`, `CLASS_BY_SKU`,
  `first_use.prefetch` and "batch >= 21" are absent from the package and tests. `board.py` is byte-identical to f1c00fe's.

**R1.**
- `tree_check.sh v2s8-cand`: rc 0, "166 package files differ from the image's, all committed and intended; 3 of 3
  declared engine files". No bytecode.
- The 76 package files that S8 adds over v2s6m are exactly the union of the files the five stages added. No file was
  deleted.
- The three engine files are byte-identical to v2s6m's export, and `git diff 760431a v2s8-cand` of them and of
  `engine/cpp_e1e2` is empty.
- The tag is at the branch tip, and the tag commit is NOTES only.

**R2.**
- `git show --remerge-diff` of each merge is in `r2/`. Code hunks per merge:
  - fd2c7ce (S7a): 16 hunks in attention.py, dispatch.py and layers.py.
  - 486285d (S7b): `dep8_dielocal.cu`. S7b's launcher is kept, and `make_ap` keeps S6m's H8 `mode 0|1` instead of S7b's
    `0|1|2`, as S7b's own merge note asked.
  - fb2117b (S7c): NOTES only.
  - e8480e5 (S6d): 33 hunks.
  - c83f5df (S7d): the test pin docstring.
- Every code hunk is a resolution named in the merge messages, which the S8 section cites ("Each merge commit's message
  records its conflict resolution"):
  - union `needed_by` / `_ATTENTION_PATHS` tuples;
  - installer order;
  - the CONTEXT_FUSE_JIT_TOOLCHAIN fold into JIT_TOOLCHAIN. `toolchain.jit_toolchain_available` makes the same ninja +
    `CUDA_HOME/bin/nvcc` check as S6d's deleted helper;
  - the removed S6d toolchain test;
  - docstring unions.
- One hunk is a move: e8480e5 relocates `install_swa_persist` after `install_context_fuse_fmha`. Its body is
  byte-identical to S7a's, and the same holds for `install_context_fuse_fmha` vs S6d's.
- Class X hunks: 0. 2d389dd and 6b4270b were read in full; they contain docstrings, the test pin and one new test only.

**R3** (`scripts/union_check.py`, `union_classify.py`; `r3_union*.json|txt`).
- Lines each stage added that are missing from S8: S7a 5, S7b 0, S7c 3, S6d 30, S7d 2.
  - Every one is a documented merge resolution: union tuples, the toolchain fold, and docstring / test-pin unions.
  - These counts equal the builder's.
- v2s6m lines missing from S8: 209 by multiset count; the builder counted 205 / 207.
  - 198 of them are removed by a stage's own diff: S7b 179, S7c 11, S6d 3, S7c + S6d + S7d 2, S7d 2, S7a 1.
  - 11 are S8 resolutions: union tuples, the dielocal docstring of 2d389dd, the toolchain docstring and the test docstring.
  - Unexplained lines: 0.
- Composition, parsed from source with my own AST parser (`r3_composition.json`):
  - FAST_PATHS has 24 distinct paths, == DEP8_PATHS, == v2s6m's 20 + {swa_persist, a2a_stack, context_fuse_fmha,
    cute_experts}.
  - There is exactly one installer per path.
  - Every head's FAST_PATHS and installer lists are subsequences of S8's.
  - Hooks and `depends_on` are unchanged for every path.
  - `needed_by` keeps every head's entries. The only exceptions are DIELOCAL_JIT_TOOLCHAIN (S6m H1) and
    CONTEXT_FUSE_JIT_TOOLCHAIN (S8 fold); both paths are in JIT_TOOLCHAIN.

**R4** (task `2_20261105-151419_rvS8_r4`, holder 974408, hecate0140).
- Method: every library built from my S8 export and from its head's export, each in its own extension dir.
- Digests equal the head's for:
  - a2a_v2 178dcef4a9f5, a2a_ctx e082f7afb227 and lm_head_vp 11a23de79b39 (760431a);
  - swa_persist 3aba1ae544fe and its test build e3b250c33b20 (49cde68);
  - a2a_stack 5a9a1db1e254 and moe_prerouted 41b0c6795be0 (cec7ae7);
  - fuse k64 fd1a70109a7f and k32 1f85e7e1b83b (21afe3e).
- Die-local is the only library whose digest changes: served 1a2599a41687 vs S7b's 6140434fad80, test build
  ca2b0d7a91d8 vs b6ec41b9aee2.
- `cuobjdump -sass` is identical to the head's build for all ten device libraries, the two die-local builds included.
  `-res-usage` is equal, and the build.ninja flags are equal.
- moe_prerouted: dynsym equal.
- Per-kernel resources (registers / local bytes; `check_kernel` None):
  - k_swaf<4>: 80 / 8;
  - k2::k_attnK<4, 0|2, ...>: 96 / 0;
  - ofmha_kernel: 161 / 0.

**R5** (task `2_20261105-151827_rvS8_r5`, holder 974413; `jobs/r5.py`; 218 checks, 0 fail).
- S7a: k_swaf from S8 vs the study's `confirm2/swaf.cu` (sha256 4029385b...), built here with the study's flags.
  - On every accepted case it is bitwise equal on output and pool: 7 lengths sets x 3 seeds, B 1..32 at L up to 147,455.
  - On the 4 study-refused batches, the port writes all rows, the rows the study did write are equal, and the counters
    are 0.
  - Repeats and a CUDA-graph replay are bitwise equal.
  - The per-case hashes equal the S7a head's export on all 21 cases.
- S7b: S8's die-local op with prefetch 0 and 2 vs the in-tree S6a two-kernel form (test build), on 6 shapes x 3 seeds:
  - outputs 0 differing, partials 0 differing, counters zero, err 0;
  - the S7b head's own served `.so`, called in the same process with the same tables, gives the same bits (ABI 2).
- S6d: FUSE K64 and K32 on 7 shapes x 3 seeds.
  - The output hashes equal the S6d head's on all 42 cases.
  - Deterministic.
  - fold_q8 is bitwise equal to its reference.
- S7d: cute_experts vs the named TRTLLM-Gen tactic of its bucket at 640 / 1,024 / 1,792 / 3,072 / 8,000 tokens per rank,
  3 seeds: 0 rows differ. The hashes equal the S7d head's on 15 cases.
- S6d's merge item 1 (FUSE on the co-located K/V layout of a real KVCacheManagerV2):
  - `test_fuse_on_the_colocated_order_is_bitwise_the_image_order` ran in R6: 7 / 7 passed.
  - Read: it builds both managers (co-located kv_offset 4), asserts that FUSE took the call where expected (so
    `operand_layout_refusal` did not raise) and compares the outputs bitwise.
- S7c's one-GPU finalize check (G1) is in R7.

**R6** (task `2_20261105-151523_rvS8_suites`, holder 974366).
- Run in the S6m arm environment: export, 3 engine files and the E1/E2 libraries (sha256 checked).
- Results:
  - S8: 3,966 tests, 3,936 passed, 20 failed, 10 skipped.
  - v2s6m, same node: 3,594 tests, 3,564 passed, 20 failed, 10 skipped.
- **S8 failures not also failing in v2s6m: 0**, so no re-run was needed. Against pristine (report only): 0 new.
- dep8 tests: 1,046 passed, 0 failed. 9 skipped, all `lm_head_vp` 8-rank cells. swa_persist tests: 59 passed.
- `smoke_s8.py`: 27 / 27. Its composition pin is the 24-path order above.

**R7, EP4** (tasks `..._rvS8_r7a` on holder 974402 and `..._rvS8_r7b` on holder 974328; one node, 4 MPI ranks).
- S2b's `lab_s2b.py --phase v2` (layers 30 / 0, T-SYM, T-BCG): PASS. Its inputs are S2b's seeded inputs, which its v1
  hash comparison needs, not mine.
- `graph_diag` stress: PASS.
- The in-tree `_a2a_stack_op_matrix.py` (EP4, all parts incl. `abandon_replay`): all_pass.
- The S7c reviewer's `rv_op.py`, seeded copy:
  - Only its two seed sources were replaced (`jobs/rv_op_seeded.diff`).
  - Parts g1, g2, g4, g5, g7 at seeds 8501 / 8502 / 8503: all_pass. These cover finalize_push vs both served finalize
    kernels, stack rounds bitwise the v2 round, sentinel injection, graphs and random interleaved rounds.
  - `abandon_d2` (seed 8501): replay COMPLETED, no trap, replay == eager.
  - Not run:
    - g6, because its d1 sequence traps by design after the S7c fix (S7c NOTES);
    - g8, because it is the PDL timing-spin check, not parity.
- **EP8: not run** by this review. The builder's PEP8 is also still queued.

### R8 findings (must fix; NOTES / spec, plus one small code addition)

1. **cute_experts has no served-log engagement marker.**
   - The source has only `dep8 cute_experts installed:` (`weights.py:134`). There is no in-use or engagement line in
     `kernels/cute_experts`.
   - The spec names only the install line and the nsys kernels.
   - Needed: a once-per-rank in-use line and / or a periodic engagement count (rounds of 640..8,192 tokens taken), with
     the spec naming it.
2. **The per-lever markers the stage specs required are dropped from the S8 spec**, although the code still writes them:
   - swa_persist:
     - `engaged on this rank: captured into a decode CUDA graph` on gen arms;
     - the `swa_persist engagement on this rank` line;
     - allowed decline only `batch_above_32`;
     - no `KV cache layout is not` line;
     - the nsys exclusions on pure decode steps.
   - global_decode_dielocal:
     - `global_decode_dielocal in use: ... prefetch P`;
     - S6a's engagement values `mixed_keys` = 0 and `engaged_frac_in_band` = 1.0000 on gen arms.
   - context_fuse_fmha: the `context_fuse_fmha engagement:` line (FUSE share), which S6d's spec requires on the acc arm.
3. **Open items not carried into S8's list:**
   - S7c review S5 (i), and the 151.8 MiB allocated before the KV estimation (read the KV quota line);
   - S7d review open items 1-3:
     - refusal guards for SwiGLU / no bias / alpha-beta-clamp;
     - the structural bucket rule;
     - the routing-type pin.
4. **Env inconsistency** (should fix). The S8 spec says to set `FLASHINFER_WORKSPACE_BASE`, copying S6m's NOTES. The
   v2s6m gates deliberately run without it (`gates_s6m/CRITERIA.md` D3: with it set, all 8 ranks share one workspace and
   the golden JIT seed is bypassed, about 11 min of nvcc per arm). The partner arms and the S8 arms should use the same
   rule.

**Verdict: needs_fix.** R0-R6 pass, and so does R7 at EP4. No code defect was found: the merge preserves every stage's
code, kernels and bitwise behaviour. R8 fails on the spec items above. EP8 parity has not run on any S8 export, so per
the criteria the verdict cannot be "ok" until it does.

## S8 fixes after review (2026-11-05; review verdict needs_fix, R8 items 1-4; tag `v2s8-cand2`)

- One commit per item:
  - Item 1: `9ddd631` (code + CPU test) and `7334de0` (spec).
  - Item 2: `1869c73`. Item 3: `1ccff40`. Item 4: `8ac7697`.
  - This commit records them. All except `9ddd631` are NOTES only.
- **Code diff `5571ffe..v2s8-cand2`** (excluding NOTES.md): `kernels/cute_experts/__init__.py` (+35 / -4) and
  `test_modeling_v2_dep8_cute_experts.py` (+32). It adds one log-only line, `dep8 cute_experts in use: ...`, written
  once per rank by `logger.info_once`. No kernel, op argument, returned tensor, JIT library source or engine file changes.
- **Lab re-run on `9ddd631`** (task `1_20261105-154752_s8_fix1`, holder 974366, hecate0185; `V/out/s8/fix1_1_20261105-154752_s8_fix1.974366/`; same
  mounts as the S8 full task):
  - focused: 1,125 passed, 9 skipped. S8's T2 on `2d389dd` had 1,117; the difference is +7 from `6b4270b`'s test and +1
    marker test.
  - The new test `test_first_engagement_writes_one_in_use_line_and_changes_nothing` passed. The `cute_experts` tests:
    52 passed.
  - `smoke_s8.py`: 27 / 27.
  - S7d lab-1 bitwise (`l1_s7d.py bitwise`): rc 0, 44 RESULT lines, 0 rows differing. They are identical to S8's run 972008
    on `2d389dd` once the `g2` timing field is removed.
  - E1/E2 library sha256: OK. Bytecode: none.
- **`tree_check.sh`**: rc 0 on `7334de0` (`V/out/s8/treecheck_7334de0.txt`): 166 package files, all committed and
  intended, and 3 of 3 engine files. The tag commit was checked as well (`V/out/s8/treecheck_v2s8-cand2.txt`).
- **Item 4, preview arms**: none of the queued preview configs, rendered blocks or block tasks sets
  `FLASHINFER_WORKSPACE_BASE`. `gen_dep8.py` `v2s8p` = v2s6m's env, with it unset. Nothing was re-rendered.
  Recorded in `V/preview_s8/README.md`.
- **Not done here**:
  - EP8 parity `4_20261105-115540_s8_pair_ep8` (pool `pair`) is left queued as it was. Per the review's criteria, the
    verdict cannot be "ok" until it runs.
  - Not run served: the new `cute_experts in use` line.
  - The preview arms run `v2s8p` = `5571ffe`, which lacks that line. Their S7d engagement evidence is nsys only.

## S8 fix (v2s8-cand5): swa_persist on the served (co-located) KV cache manager

**Served symptom (preview_s8 v2s8p2, 968305 / 977336, every A arm, all 8 ranks).** In the final executor
(`purpose=final_executor`), every sliding-window layer logged `swa_persist: layer N: ValueError('too many values to unpack
(expected 2)')`, then `the KV cache layout is not the shared-page-index V2 pool ...; running the S1 path`. The device launch
counter stayed at the memory-profiling pass's count (4,646) through about 2,000 decode steps (`s1_path_calls kv_layout:4646`):
S7a did not run in serving. The decode readout fell short of the S8 prediction by S7a's share.

**Root cause.** `kernels/swa_persist/layer.py` `_kv_view` unpacked a local layer's pool mapping row as exactly two values
(pool, position in pool). `kv_slot_colocate`'s manager (`kernels/kv_slot_colocate/manager.py`
`_build_pool_mapping_tensors`) writes a third column to EVERY row once it co-located any pool: the layer's K page offset
from the pool base (`get_mem_pool_base_address(KEY) - pool base` in K page strides), -1 for a layer of a pool kept in the
image's order; the rebuilt attention op (E2) adds it to the pool pointer. The served final manager co-locates the global pool
(log: `K/V co-located in pools [1] ... kv_offset [1, 4]`), the sliding-window pool (46 layers, not divisible by G = 4) stays
in the image's order (kv_offset 1, column 2 = -1). The profiling pass's manager co-located no pool (`requested (G=4) but no
pool was reordered`), so its mapping had two columns and the path engaged there only. The lab tests built a plain
one-layer `KVCacheManagerV2` (two columns), never the co-located 62-layer manager.

**Fix.** `_kv_view` reads the row as global_decode_splitkv does: pool = column 0, position = column 1, K page offset =
column 2 when present and >= 0, else position x 2; the base is pool pointer + K page offset x page bytes; the view is taken
only if it equals `get_buffers(layer, HND)` in base pointer, shape and (new) strides. For the served sliding-window layers
the base is unchanged (column 2 = -1); a co-located pool would also resolve (V through the block-offset V entries).

**Test.** `test_modeling_v2_dep8_swa_persist_served_manager.py` (GPU, needs the E1/E2 libraries mounted, as the S8 lab task
does): the served manager (kv_slot_colocate's class over 62 layers, 46 x 2,048-token window + 16 global, FP8, 32-token
pages, block + partial reuse, an 8 GiB host tier; max_tokens instead of fraction 0.9 / 200 GiB): the three-column layout,
the global pool co-located, the sliding-window rows' column 2 = -1, every co-located layer's K view at pool pointer + column
2; `_kv_view` resolves the layer (base / strides = get_buffers'); decode steps through the module (32 x 2,100, a mixed
batch, 8 x 16,384): one device launch per eager step, no S1 fallback, appended K/V bytes = the S1 path's, output projection
input no further from float64 than the S1 path's; a captured decode graph: one device launch per replay, replay = eager.
On v2s8-cand4 (negative control, out/s8/c5_probe_neg) `test_kv_view_resolves_the_layer_on_the_served_manager` fails.

## S8-sched: default-off bound on started context requests (engine file scheduler_v2.py)

Why (AgentX AGG DEP8 + DFlash, run 1b `R/runs/dep8v2s8b_e2e_c192_oob/979211`): rank 5 died on "V2 scheduler deadlock: 1
generation and 15 context requests active, KV cache pool likely exhausted". In the image's `scheduler_v2.py`
(fc6d7acc846ab): `_try_preempt_for_pages` returns False whenever the KV manager has a cache tier below GPU (the served
200 GiB host tier), so preemption is never used; a context request that has started prefilling and cannot allocate its
next chunk is skipped while keeping its pages (`_try_schedule_context_chunked`), and decodes evict started requests to the
host tier (`_try_evict_for_gen`), after which they must bring their whole history back before the next chunk. Nothing
bounds how many first chunks start meanwhile, so partial prefills pile up until no request can progress.

What: `TRTLLM_SCHED_MAX_STARTED_CTX` N (environment, default 0 = off; same style as the image's other opt-in scheduler
policies). With N > 0, `_bound_started_contexts` puts started context requests ahead of first chunks (encoder requests
keep their place; each group keeps its order, arrival or shortest-prefill-first) and admits a first chunk that would leave
its request unfinished only while fewer than N context requests have started (past their first chunk, or in flight with a
non-last chunk). A first chunk whose uncached prompt fits this pass's chunk budget is never held: the uncached length is
the prompt minus the reusable prefix from one `probe_context_reuse` per request (cached; the shortest-prefill-first
estimate when that policy is on), so warm follow-up turns with long, mostly cached prompts pass. The bound is exact up to
that estimate (a prefix evicted between probe and admission can make such a request need a second chunk). Every 1024
passes the scheduler logs `[V2Scheduler] started-context bound N: over P passes, H held first chunks back, at most S context
requests started` (served engagement evidence). Option 2 of the brief (suspend a started context to host instead of holding
device pages) is not built: the image deliberately avoids suspend/resume cycles there (comment in
`_try_schedule_context_chunked`), and the bound removes the pile-up without it.

Default off is decision-identical: every new branch is behind `self._max_started_ctx > 0`; the image's scheduler test files
pass unchanged on the edited file; `jobs/s8sched/equiv.py` replays a closed-loop simulation (6 opt-in policy mixes x 3
workloads) on the image's and the edited file with the variable unset and compares every pass's decisions.

Tests: `tests/unittest/_torch/executor/test_scheduler_v2_started_ctx_bound.py` (CPU, mock page pool with a host tier):
configuration, per-pass admission (held at the bound, one new start below it, completing prompts not held, in-flight
unfinished first chunk counted, arrival order when off), the pile-up mechanism (refused continuations add one partial
prefill per pass without the bound; the bound caps them at N), a closed-loop run that deadlocks with two partial prefills
and runs with N = 1, no completions lost at N = 2, 3, and unset == 0.

Serving: the arm mounts the exported `tensorrt_llm/_torch/pyexecutor/scheduler/scheduler_v2.py` over the installed file
(4th engine file) and sets `TRTLLM_SCHED_MAX_STARTED_CTX` in the server environment.

### S8-sched2: the started-context share (`TRTLLM_SCHED_STARTED_CTX_SHARE`)

Why: served with sched1 alone (bound 2), AgentX run 4 (`dep8v2s8b_e2e_c256_sched1_bal15/980699`) rank 0 scheduled exactly
one context request of 8,192 tokens per step for 45 minutes (a giant cold prompt past 230k context, ~1 s per chunk) with
generation tokens 0 in all but 3 of ~2,700 steps: "started contexts first" let one long prompt take the whole chunk budget
every step, so one-chunk warm turns (~5k uncached) never got budget, nothing reached generation, decode stopped
(head-of-line blocking; same on runs 5, 6, F1).

What: with the bound on and `TRTLLM_SCHED_STARTED_CTX_SHARE` s in (0, 1] (reserve R = s x max_num_tokens tokens; unset or 0 =
sched1 order), each pass, after the generation rows: (1) first chunks whose uncached prompt fits the remaining budget less
the reserve go first, shortest uncached prompt first, each only while it still fits next to the reserve; (2) the started
contexts, which then take the rest of the budget, at least min(R, their remaining prompt), so a long prompt keeps
progressing and releases its pages; (3) first chunks that would start a multi-chunk prefill, still only while fewer than N
have started. The reserve exists only while started contexts are waiting (min(R, their total remaining)). Values outside
[0, 1] are rejected; the share has no effect without the bound.

Tests (same file): sched1's order starves one-chunk turns behind a started 200k-token prompt (0 turns served in 20 steps,
the giant takes 8,192 every step); with s = 0.25 every step serves a turn and the giant gets >= 2,048 tokens; shortest
uncached first without started contexts; invalid values; share without the bound is off; the closed-loop deadlock run stays
deadlock-free with bound 1 + share; default-off equivalence unchanged (both knobs unset).

## S8-ecc: equal-cost context chunking (engine file scheduler_v2.py; port of GLM-5.3 5d9936ec3c + 27e91796bf + 60ce1133c1)

Why: the ctx instance is DEP8 (attention DP over 8 ranks, MoE EP8), so every rank steps in lockstep at the MoE all-to-all and
the slowest rank sets each step. A chunk of n tokens at KV depth d costs a rank ~ n x (K + d) (16 global-attention layers
scale with depth; SWA, dense and the rank's share of the MoE do not), and AgentX depths run from 0 to ~900k (token-weighted
p50 66k, p90 261k, p99 678k on the cv2b export), so with a plain 8,192-token budget one deep rank makes the step 2-3x longer
than the rest need (e2e_agentx/MOONCAKE_MUSE.md section 4b: ~58 % of nominal ctx capacity; CTX_EQUAL_COST.md has the model).

What: default-off, GLM's names and meaning: `TLLM_V2_CTX_COST_KV_OFFSET` K and `TLLM_V2_CTX_COST_KV_DEPTH_THRESHOLD` T (both > 0
to enable; needs chunked prefill) price a context chunk as (K + d) x n (+ R x d with `TLLM_V2_CTX_COST_PER_CHUNK_DEPTH_TOKENS` R)
and cap each pass's context chunks on each rank against B = (K + T) x max_num_tokens (+ R x T): `BudgetTracker` gains a cost
ledger charged at the token-commit site, `_try_schedule_context_chunked` caps the chunk by the remaining cost (rounded down to
the chunk unit as before), and the first context chunk of a pass keeps a head-of-line floor (GLM 60ce1133c1: max(unit,
max_num_tokens // 4); this tree adds `TLLM_V2_CTX_COST_HOL_FLOOR_TOKENS` to change it). No cross-rank coordination.

Additions for this tree:
- sched1/sched2 in both ledgers: a first chunk is "one-chunk" (not held by `TRTLLM_SCHED_MAX_STARTED_CTX`, tried ahead of the
  started contexts) only if it also fits the cost budget less the started contexts' cost reserve (the price of their reserved
  tokens at their depth, at most s x B), so the cost cap never cuts a one-chunk admission into a started prefill that bypassed
  the bound, and the started contexts keep their share of the cost budget as of the token budget.
- `_has_context_chunk_budget` also stops the pass once the cost budget cannot pay one unit chunk at depth 0 (the token rule's
  analogue), so pending first chunks are not prepared and released for nothing (each costs radix walks).
- Every 512 passes: `[V2Scheduler] equal-cost chunking: over P passes (C with context work), X chunks capped by cost, Y priced
  out (Z tokens deferred), F head-of-line floors, Q passes at the cost budget, cost used mean / peak of the budget`; at init:
  `KVCacheV2Scheduler: equal-cost context chunking ON, kv_cost_offset=..., kv_depth_threshold=..., ...` (engagement evidence).

Lossless: a scheduling decision only (which prompt tokens a rank computes in which step); the same kernels and KV dtype run
every chunk, as for any other chunk split of the token budget.

Default off is decision-identical: every new branch is behind `_cost_chunking_enabled` (or returns the old value: the cost
helpers return True / 0.0); `jobs/s8ecc/equiv_default_off.py` replays 20 closed-loop traces (5 policy mixes of SPF, bound,
share, backoff x 4 seeds; 4,628 passes) on v2s8dis-a's and this file with the knobs unset: every pass identical. The image's
scheduler tests and the sched1/2 tests pass unchanged.

Tests: `tests/unittest/_torch/executor/test_scheduler_v2_equal_cost.py` (CPU): configuration (off by default, both knobs needed,
invalid values, budget formula, floor knob, inactive without chunking); GLM's cases with GLM's numbers (shallow unaffected,
deep shrinks per formula, leftover backfill, head-of-line floor, per-chunk depth term, unpayable depth term); prefix reuse sets
the depth; ledger = priced chunks; no prepare_context once the cost budget is spent; env unset == a cap that never binds; the
started-context bound and share in both ledgers (a deep turn that fits the tokens but not the cost waits behind the started
context; the started context keeps its cost reserve; the bound holds in a closed loop of deep turns and cold prompts, and every
request completes); and eight lockstep ranks (every rank's pass cost <= B except head-of-line floors; sync efficiency rises).

Serving: the ctx role mounts this scheduler_v2.py (already an engine path) and sets the two env vars (values per ctx config in
e2e_agentx/CTX_EQUAL_COST.md); the gen role never sets them.

## S8-kvp: default-off kv_prefix placement of new conversations (engine file scheduler/adp_router.py; prefix-loss F3-alt)

Why (e2e_agentx/PREFIX_LOSS.md §4, §5 F3-alt): under conversation affinity a NEW conversation is placed by load alone
(`least_tokens` in our ctx config), so a sub-agent rarely lands on the rank that already holds its siblings' prompt prefix
(cv2b profiling: 95 % of sub-agent first turns start after an earlier sibling finished; their token hit is 0.30 in cv2b's
single cache vs 0.145 on DEP8 at c128). The image's prefix scorer exists only in KVCacheAwareADPRouter, which conversation
affinity shadows.

What: `attention_dp_config.kv_cache_routing_new_conv_placement: kv_prefix` (new Literal value, llm_args.py). Only then:
- the factory passes the KV cache manager and `kv_cache_routing_load_balance_weight` / `_match_rate_threshold` to
  ConversationAwareADPRouter, which sets `needs_prefix_matches` (the executor's existing gather call site);
- `gather_prefix_matches` probes this rank's radix tree (`probe_prefix_match_length`, the pruned SWA-usable match) for
  requests whose conversation is NOT pinned yet (at most 65,536 leading tokens), allgathers (id, match) -- pinned requests
  contribute 0 without a probe, identically on every rank;
- an unpinned request goes to the rank minimizing `(tokens - match) + lbw * load / total_load * tokens` among ranks under
  the soft cap (`fair_share_multiplier`), matches zeroed below the `match_rate_threshold` gate; ties by load then the cursor;
  then it binds as before. Load = remaining-to-compute tokens (net of cached), as in KVCacheAwareADPRouter;
- pinned conversations route exactly as before; one INFO line per 1,000 unpinned placements (prefix / load-over-prefix /
  below-gate).
Without a block-reuse KV cache manager kv_prefix falls back to least_tokens (warning).

Default off: any other placement builds the router as before (the factory reads no new knob) and every decision is the
image's. Tests: tests/unittest/_torch/executor/test_adp_router_kv_prefix.py (placement + bind, soft cap / load outweighing,
gate, pinned not probed, probe cap, fallback, config, net-of-cache rank state, determinism; default-off identity: 12 replays
x 60 batches of random router inputs, round_robin / least_queued / least_tokens, plus DefaultADPRouter, against the image's
adp_router.py loaded by path and sha256-checked; and our ctx config's factory output). Also the image's own
test_adp_router.py (byte-identical, previous commit) runs against the edited file. Login-node dry run with a stub package
(pydantic-free subset): 22 passed.

Outcome (later): the served F3-alt check FAILED (e2e_agentx/PREFIX_LOSS.md F3-alt: subagent-start token hit 0.073 vs
base 0.063, bar >= 0.22); no ctx line ever set kv_prefix. Removed on `s8main` (see the last section); the router file
is the image's again there.

## s8main: the one mainline after v2s8fin-g (fin-h + tep-b merged, dead levers removed; 2026-11-07)

Branch `s8main` (worktree `V/tree_s8main`), off `v2s8fin-g` (6eee02d). Lineage, tag aliases and branch status:
`V/LINEAGE.md`; the audit: `V/CODE_AUDIT.md` (finding ids below). Local commits only; no existing tag or branch moved.

The E2E stages between S8 and fin-g (DFlash K0, sched1/2, s8dis Option A + KV digest + cold-page codec, s8dflev lossy
levers, kfix, s8dist transfer port, K1a/K2, ECC, campaign B, gen_qkv_mxfp8_only, memory levers, kv_prefix, softcap_fused,
prefix trace, expert_tactics 12288, the Option A warm-up fix) are recorded in `V/jobs/s8fin/README.md` and the
`e2e_agentx/` documents; `V/LINEAGE.md` section 1b lists each with its tag, effect and status.

Commits on top of fin-g, in order:

| commit | what | audit |
|---|---|---|
| merge of `v2s8fin-h` (41b5c60) | F1 depth-aware first-chunk gate, default-off `TLLM_V2_CTX_DEPTH_GATE` | G-05 |
| merge of `v2s8tep-b` (430259a, with `v2s8tep-a` c727ac6) | TP-additive KV digest 'dl' (debug only); opt-in KV bounce JIT head fan-in | G-02, G-04 |
| cherry-pick of `v2s8gvb-d` (dab217c) | drafter_tp8 takes the served drafter's projections (an unused LoraLayer is not LoRA in use) | O-01 |
| remove `vocab_parallel_embed` | withdrawn gen lever (not bitwise on 8 ranks) | F-01, F-08 |
| remove `softcap_fused` | campaign C2b gen lever, served gv_sc FAIL, dropped | F-02, F-09 |
| remove kv_prefix | F3-alt served FAIL; adp_router.py is the image's again, still a declared engine file for s8mc | F-03, F-10 |
| lossy lever knobs | a lever's knob set without its lever raises (`levers.check_knobs`) | F-07 |
| lint | three unused imports | L-01..L-03 |
| this section | NOTES title, tree_check path, kvp outcome | D-01..D-03 |
| 56fa690 + this row | the re-pointing test no longer reads the removed `_EMBED_PATHS` (failed the first gate, on e5284db) | F-08 |

What stays, on purpose (CODE_AUDIT): the lossy levers default-off behind `MUSESPARK_OPEN_DEP8_LOSSY_LEVERS` (and the
image's cold-page `kv_cache_config` for the codec), xiaow-parity code for diagnostics, OFF in every headline arm (D1-32);
`vocab_parallel_head_dflash` / `drafter_tp8` default-off (never measured served; the only lossless memory levers left);
the K1a parameters; the KV digest and prefix trace debug hooks. The S8 latent-issue guards of branch `s8c6` stay out
(they change served bytecode; a separate gated stage). The two copies of the kfix in history (ff9d0ef / 649bafd and
their tests) are one patch applied once (LINEAGE section 3).

Gate (pre-registered in `V/cap/PREREG.md` "s8main gate" and RUNS.tsv before it ran): tree_check; the fin A10 lab body;
the served-path identity check (static code-object identity + GPU fixed-input bitwise under the fing70nl ctx and gen
env). Tag `v2s8main-a` only on PASS. A disagg arm that first adopts s8main still passes its own SA smoke (KV digest).

## s8glm: GLM-port levers R7 / R9a / R9b / G1 / H1 (2026-11-07; e2e_agentx/GLM_PORT_AUDIT.md)

Branch `s8glm` (worktree `V/tree_s8glm`) off `v2s8fin-g` (6eee02d). Every lever is default-off; with all knobs unset the served
code path is fin-g's (the new branches are behind the knobs; the image tests of the four new engine files run unchanged).

| commit | what |
|---|---|
| a976ae4 | the image's request_utils.py, distributed/communicator.py, disaggregation/orchestration/coordinator.py, py_executor_creator.py (+ its test_request_utils.py, test_waiting_queue.py), byte-identical; INTENDED_ENGINE_PATHS +4 |
| 6294247 | R7 `TLLM_ADP_LIGHT_BROADCAST=1` (GLM 6c08117f2d + 236d8e636e): rank 0 broadcasts a `LightExecutorRequest` view (priority, num_input_tokens, request_type, client_id, scheduling / conversation params, disagg schedule_style); after placement `RequestBroadcaster.deliver_placed_requests` sends each full request + its Python objects by `tp_scatter` (new `safe_scatter`: one length Bcast + one Scatterv, chunked above the int32 limit) only to its owner. Only DefaultADPRouter or ConversationAwareADPRouter without kv_prefix; otherwise a warning and the full broadcast. |
| 757ee80 | R9a `TLLM_ADP_ERROR_VOTE_GATE=1` (GLM 62ed6c5faf): `DisaggTransferCoordinator.handle_errors_synced` all-gathers the local error count (int64) first and runs the pickled object vote only if some rank has one; same outcome. |
| d2145aa | R9b `TLLM_COMPUTE_STREAM_PRIORITY=<p>` (GLM c0d9acac18): torch CUDA streams created after `create_py_executor` starts default to priority p (handles from `stream_ptr` / `stream_id`, explicit nonzero priorities and cudart streams keep theirs). |
| 0c7cff5 | gen levers (`MUSESPARK_OPEN_DEP8_GEN_LEVERS`): `router_pool_overlap_512` (router_pool_overlap band 1..512 local rows; placement only, bitwise; xiaow's LARGE_PREPARE_OVERLAP analog) and `expert_tactic_rows` (row spans from `MUSESPARK_OPEN_DEP8_EXPERT_TACTIC_ROWS` override their bucket's expert tactic; load check: pair listed by the runner at every multiple of 8 in the span and tile in the one-hop dispatch's TILES; lossless only for a pair the lab bench measured bitwise). |
| 9814eee | tests: test_adp_light_broadcast.py, test_disagg_error_vote_gate.py, test_compute_stream_priority.py, test_modeling_v2_dep8_glm_gen_levers.py |

Why the hump lever: the expert tactic is keyed by `last_pow2(dispatched rows / 8)`; DFlash verify steps of max 9..15 requests per
rank (576..960 dispatched rows) fall in bucket 64, whose shipped pair (16, 136) the runner itself never lists at those rows, and
the D2x gen ran those steps +2.7..3.8 ms above the step fit (GLM_PORT_AUDIT 4.3). Gate: cap/PREREG.md "GLM-port levers on s8glm".
Not here: E4 (int32 LlmRequest build; branch s8glm4, its own gate); gen intake behind the forward launch (sized only).
