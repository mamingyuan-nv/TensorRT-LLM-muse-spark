#!/bin/bash
#SBATCH --account=coreai_comparch_inferencex
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --job-name=l1x-slots
#
# The slot engine (TRTLLM_MOONCAKE_STORE_L1_EXCLUSIVE=2, l1_slots.py) on the production replay of l1x_stress.py, one
# process per GPU, the checkout's package grafted onto the image:
#   GPU 0  warm-up replay (job 1976357's requests at 0.205/s), slot engine: computed blocks written through, loads
#          promoted, 30 % of their store copies removed by the emulated evictor (feedback) and written back on eviction
#   GPU 1  steady-state replay (2.4x the requests, a third computed), slot engine, as GPU 0
#   GPU 2  steady-state replay, slot engine with computed blocks exclusive too (--write-through 0)
#   GPU 3  steady-state replay, the first engine with the burst fixes (=1): the host-cost reference
# Targets (stress.* checks): loss <= 5 % (2 % is the goal), guard quiet, hook + after-schedule mean <= 5 ms, slowest
# <= 50 ms net of garbage collections. Then the unit tests of both engines inside the image (CPU, package grafted).
#
#   L1X_IMG=/path/image.sqsh L1X_REPO=/path/repo L1X_OUT=/path/out sbatch l1x_slots_replay.sbatch
#
# env: L1X_STEADY (the steady-state replay's arguments), L1X_ARGS (extra arguments for every replay),
#      L1X_LOG_LEVEL (default info: the engines' 30 s lines).
set -uo pipefail
IMG=${L1X_IMG:?set L1X_IMG to the container image}
REPO=${L1X_REPO:?set L1X_REPO to the checkout}
OUT=${L1X_OUT:?set L1X_OUT to the results directory}
STEADY=${L1X_STEADY:---arrival-per-s 0.5 --computed-scale 0.3}
LOG_LEVEL=${L1X_LOG_LEVEL:-info}
mkdir -p "$OUT"
echo "job ${SLURM_JOB_ID:-} node ${SLURM_JOB_NODELIST:-$(hostname)} image $IMG repo $REPO out $OUT"

srun --mpi=none --nodes=1 --ntasks=1 --cpu-bind=none --container-image="$IMG" --no-container-mount-home \
  --container-mounts="$REPO:$REPO,$OUT:$OUT" \
  bash -c 'repo=$0; out=$1; args=$2; steady=$3; log_level=$4
    export PYTHONDONTWRITEBYTECODE=1
    harness="$repo/tests/microbenchmarks/l1_exclusive/l1x_stress.py"
    run() {  # gpu, name, label, arguments...
      local gpu=$1 name=$2 label=$3; shift 3
      echo "$name (gpu $gpu): $label: $*" > "$out/$name.log"
      TLLM_LOG_LEVEL=$log_level python3 "$harness" --device "$gpu" --src "$repo" --out "$out/$name" "$@" \
        >> "$out/$name.log" 2>&1
    }
    run 0 slots_warm "warm-up replay, slot engine" --workload replay --engine 2 $args &
    p0=$!
    run 1 slots_steady "steady-state replay, slot engine" --workload replay --engine 2 $steady $args &
    p1=$!
    run 2 slots_steady_exclusive "steady-state replay, slot engine, computed blocks exclusive" --workload replay \
      --engine 2 --write-through 0 $steady $args &
    p2=$!
    run 3 mirror_steady "steady-state replay, first engine" --workload replay --engine 1 $steady $args &
    p3=$!
    rc=0
    for p in $p0 $p1 $p2 $p3; do wait $p || rc=1; done
    for name in slots_warm slots_steady slots_steady_exclusive mirror_steady; do
      echo "===== $(head -1 "$out/$name.log")"
      grep -E "^(PASS|FAIL|report|OVERALL)" "$out/$name.log" || tail -30 "$out/$name.log"
    done
    echo "===== unit tests (CPU, both engines)"
    python3 - "$repo" > "$out/unittest.log" 2>&1 <<PY
import sys
repo = sys.argv[1]
sys.path.insert(0, repo + "/tests/microbenchmarks/l1_exclusive")
sys.path.insert(0, repo + "/tests/unittest/_torch/executor")
import l1x_stress
l1x_stress.graft_mooncake_store(repo)
import pytest
sys.exit(pytest.main(["-q", "--noconftest", "-p", "no:cacheprovider",
                      repo + "/tests/unittest/_torch/executor/test_mooncake_store_l1_exclusive.py",
                      repo + "/tests/unittest/_torch/executor/test_mooncake_store_l1_slots.py"]))
PY
    urc=$?
    tail -3 "$out/unittest.log"
    [ $urc -eq 0 ] || rc=1
    exit $rc' \
  "$REPO" "$OUT" "${L1X_ARGS:-}" "$STEADY" "$LOG_LEVEL" 2>&1 | tee "$OUT/replay.log"
rc=${PIPESTATUS[0]}
grep -E "^OVERALL" "$OUT/replay.log" || echo "no OVERALL line (crash or timeout; see $OUT/*.log)"
exit "$rc"
