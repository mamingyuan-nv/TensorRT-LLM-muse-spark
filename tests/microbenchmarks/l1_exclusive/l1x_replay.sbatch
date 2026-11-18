#!/bin/bash
#SBATCH --account=coreai_comparch_inferencex
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --job-name=l1x-replay
#
# Before/after replay of a production context rank (l1x_stress.py --workload replay): one container task on one node,
# one process per GPU, all with this checkout's harness, each grafting a version of the mooncake_store package:
#   GPU 0  warm-up replay (the job's requests at 0.205/s), the package before the fix (L1X_OLD): expected to FAIL
#          stress.replay_loss (the reproduction)
#   GPU 1  warm-up replay, the fixed package (L1X_NEW)
#   GPU 2  steady-state replay (2.4x the requests, a third of the tokens computed: mostly loads, ~1.5 GiB/s of
#          evictions as in the measurement window), before the fix: expected to FAIL
#   GPU 3  steady-state replay, the fixed package
# Then, on GPU 0, the original mixed workload with the fixed package and 64 stale mappings injected (the byte guard
# must drop them and nothing else; no wrong object may reach the store), and the L1-exclusive unit tests of L1X_NEW
# inside the image (CPU, the package grafted as the stress does).
#
#   L1X_IMG=/path/image.sqsh L1X_NEW=/path/repo_new L1X_OLD=/path/repo_old L1X_OUT=/path/out sbatch l1x_replay.sbatch
#
# env: L1X_IMG (container image), L1X_NEW / L1X_OLD (checkouts on storage the node mounts: tensorrt_llm/ with the
#      mooncake_store package, and tests/), L1X_OUT (results), L1X_ARGS (extra arguments for the replays),
#      L1X_STEADY (the steady-state replay's arguments), L1X_LOG_LEVEL (default info: the pre-saver's 30 s lines).
# Result: $L1X_OUT/replay.log ends with one OVERALL line per process; $L1X_OUT/gpu<i>.json and gpu<i>.log per process,
# mixed.json / mixed.log, unittest.log.
set -uo pipefail
IMG=${L1X_IMG:?set L1X_IMG to the container image}
NEW=${L1X_NEW:?set L1X_NEW to the checkout with the fix}
OLD=${L1X_OLD:?set L1X_OLD to the checkout before the fix}
OUT=${L1X_OUT:?set L1X_OUT to the results directory}
STEADY=${L1X_STEADY:---arrival-per-s 0.5 --computed-scale 0.3}
LOG_LEVEL=${L1X_LOG_LEVEL:-info}
mkdir -p "$OUT"
echo "job ${SLURM_JOB_ID:-} node ${SLURM_JOB_NODELIST:-$(hostname)} image $IMG new $NEW old $OLD out $OUT"

srun --mpi=none --ntasks=1 --cpu-bind=none --container-image="$IMG" --no-container-mount-home \
  --container-mounts="$NEW:$NEW,$OLD:$OLD,$OUT:$OUT" \
  bash -c 'new=$0; old=$1; out=$2; args=$3; steady=$4; log_level=$5
    export PYTHONDONTWRITEBYTECODE=1
    harness="$new/tests/microbenchmarks/l1_exclusive/l1x_stress.py"
    run() {  # gpu, log name, label, src, arguments...
      local gpu=$1 name=$2 label=$3 src=$4; shift 4
      echo "$name (gpu $gpu): $label: --src $src $*" > "$out/$name.log"
      TLLM_LOG_LEVEL=$log_level python3 "$harness" --device "$gpu" --src "$src" --out "$out/$name" "$@" \
        >> "$out/$name.log" 2>&1
    }
    run 0 gpu0 "warm-up replay, before the fix" "$old" --workload replay $args &
    p0=$!
    run 1 gpu1 "warm-up replay, the fix" "$new" --workload replay $args &
    p1=$!
    run 2 gpu2 "steady-state replay, before the fix" "$old" --workload replay $steady $args &
    p2=$!
    run 3 gpu3 "steady-state replay, the fix" "$new" --workload replay $steady $args &
    p3=$!
    rc=0
    for p in $p0 $p1 $p2 $p3; do wait $p || rc=1; done
    run 0 mixed "mixed workload, the fix, stale mappings injected" "$new" --inject stale:64 || rc=1
    for name in gpu0 gpu1 gpu2 gpu3 mixed; do
      echo "===== $(head -1 "$out/$name.log")"
      grep -E "^(PASS|FAIL|report|OVERALL)" "$out/$name.log" || tail -30 "$out/$name.log"
    done
    echo "===== unit tests (fixed package, CPU)"
    python3 - "$new" > "$out/unittest.log" 2>&1 <<PY
import sys
repo = sys.argv[1]
sys.path.insert(0, repo + "/tests/microbenchmarks/l1_exclusive")
import l1x_stress
l1x_stress.graft_mooncake_store(repo)
import pytest
sys.exit(pytest.main(["-q", "--noconftest", "-p", "no:cacheprovider",
                      repo + "/tests/unittest/_torch/executor/test_mooncake_store_l1_exclusive.py"]))
PY
    urc=$?
    tail -3 "$out/unittest.log"
    [ $urc -eq 0 ] || rc=1
    exit $rc' \
  "$NEW" "$OLD" "$OUT" "${L1X_ARGS:-}" "$STEADY" "$LOG_LEVEL" 2>&1 | tee "$OUT/replay.log"
rc=${PIPESTATUS[0]}
grep -E "^OVERALL" "$OUT/replay.log" || echo "no OVERALL line (crash or timeout; see $OUT/*.log)"
exit "$rc"
