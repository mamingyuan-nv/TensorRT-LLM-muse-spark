# dep8 lab harnesses (2 nodes x 4 GPUs, real 62-layer model)

Not unit tests: nothing here is collected by pytest (no `test_` prefix) and nothing runs in CI, which has no 2-node
MNNVL system. These are the DESIGN.md 6.7 lab tests of the `muse_spark_open_816b_a42b_nvfp4__sm_107__dep8` target.

| file | what |
|---|---|
| `_tbcg0_identity.py` | T-BCG-0: the S0 identity. The engine's own `create_py_executor` builds the shell with the stage's real `TARGET_PATHS`, loads the checkpoint, sizes the KV cache and captures its graphs; the executor loop is not started; the harness drives `model_engine.forward` with hand-built `ScheduledRequests` on all 8 ranks and compares the served `Dep8Core.forward` with `MuseSparkOpenModel.forward` on the same adopted instance (final hidden states, logits, a per-layer exact fingerprint), plus a repeat (determinism) and two negative controls (1 ulp on one layer's output, test-only hook). Cases: decode B = 32 per rank at long KV through `CUDAGraphRunner` and eagerly; bucket-1,792 breakable-graph replay with rank 0 one 1,600-token context and ranks 1..7 32 decode rows; an eager 8,000-token context step; then the last two with a 139,008-token cached prefix per context. Docstring has the details. |
| `run_tbcg0.sbatch` | the job: recipe env + engine args of `configs/dep8v2s0_gen.yaml`, the stage export mounted read-only, one rank per GPU, watchdog per phase (a hang fails). |
| `submit_tbcg0.sh` | `submit_tbcg0.sh [<lab rev>]` (STAGE=v2s0): exports the lab commit and the stage tag (`tools/tree_check.sh`), refuses non-test changes vs the tag, a dirty worktree or a leaking submitting shell, submits. |

Output: `_an/dep8_v2/out/lab/tbcg0/job_<id>/` (`summary.txt` = the `RESULT` / `VERDICT` lines of rank 0,
`summary.json`, `rank<k>.json`, `rank<k>.log`, `meta.txt`, `env.sh`). A case passes when, on all 8 ranks, `d8` equals
`builtin` bit for bit (hidden states and logits; per-layer fingerprints where they cover real rows only), `d8` equals
`d8_rep`, the expected path ran (decode-graph replay, bucket-1,792 replay, or eager), every value is finite, and the
`neg_bf16` control is detected on every rank.

## Results

T-BCG-0 (DESIGN 6.7, the S0 identity), stage tag `v2s0` = `2ebad6d` (export `out/lab/tbcg0/v2tree_v2s0_2ebad6dfa81d`),
recipe `configs/dep8v2s0_gen.yaml` (md5 `525f95d1...`), seed `cache/_tuned/dep8_v2s0_seed.json`, image fc6d7acc84.
Comparisons are bitwise on integer views (`compare`: int16 / int32 views of BF16 / FP32), on all 8 ranks.

| job | lab commit | nodes (HBM class) | identity `d8 == builtin` | determinism `d8 == d8_rep` | `boot == d8` | negative controls | VERDICT_ALL |
|---|---|---|---|---|---|---|---|
| 958950 | `58e8221` | hecate0109 + hecate0110 (A, A) | all 6 cases, all ranks | all 6 cases | A_graph, B_bcg (others n/a) | 1-ulp single-element BF16 control missed on some ranks in B_bcg (absorbed by the next layer's e4m3 Q/K/V quantization; only the layer fingerprints saw it) | `pass: false` (control only) |
| **959209** | `a0a3d73` | hecate0202 + hecate0204 (A, A) | **all 6 cases, all ranks** | **all 6 cases** | A_graph, B_bcg (others n/a) | **`neg_bf16` (1 ulp on every element of row 0 of layer 30's BF16 hand-over) detected on all 8 ranks in all 6 cases (hidden states and logits); `neg_fp32` (residual) detected on all ranks in A_graph, B_bcg, C_eager** | **`pass: true`** |

959209 (COMPLETED, 19:05, 2026-11-04 01:22-01:41) reproduces 958950 case for case: identity, determinism and boot-vs-d8 are
equal in every case (A_graph decode-graph replay B=32; A_eager; B_bcg bucket-1,792 replay, rank 0 one 1,600-token context and
ranks 1..7 32 decode rows; C_eager 8,000-token context; Bp_bcg / Cp_eager the same with a 139,008-token cached prefix), every
value finite, the expected path ran on all ranks in all arms (decode graph / BCG / eager), and `d8` ran `DecodeTarget` /
`PrefillTarget` with no built-in fallback. The only change between the two jobs is the stronger negative control, which now
makes the gate able to fail on every rank. **T-BCG-0: PASS (959209).**
Note: both jobs ran with `MASTER_ADDR` = the head node's IPv6 link-local address (`getent hosts`); fixed afterwards in
`run_tbcg0.sbatch` (`getent ahostsv4`), no effect on the bits compared.
