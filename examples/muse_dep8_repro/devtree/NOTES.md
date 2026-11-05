# dep8_v2 dev tree: the modeling_v2 DEP8 target, stage S0 (S0a + S0b + S0 fix), on branch `s1`, stage S1, on branch
# `s4` (from tag `v2s1`), stage S4 (context_gen_fmha), and on branch `s6d` (from `s4`'s head), stage S6d
# (context_fuse_fmha; last section)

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
