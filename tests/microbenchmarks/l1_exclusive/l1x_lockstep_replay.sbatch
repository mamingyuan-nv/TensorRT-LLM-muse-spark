#!/bin/bash
#SBATCH --account=coreai_comparch_inferencex
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --job-name=l1x-lockstep
#
# Four attention-DP ranks in lockstep on one node (l1x_stress.py --workload replay --lockstep-world 4): one process per
# GPU, each its own context rank's replay (own requests, KV cache, store), and a gloo all-reduce of (host ms, still
# busy) right before every forward -- a forward starts when the slowest rank's host reached it, as with the MoE
# all-to-all. Each process reports its own host time, the slowest rank's and how long it waited for the others.
#   run 1: the slot engine (TRTLLM_MOONCAKE_STORE_L1_EXCLUSIVE=2), steady-state mix
#   run 2: the first engine (=1, with the burst fixes), steady-state mix (the reference)
# Runs as an sbatch file or as plain bash inside a held allocation (tools/devbox_run.sh: SLURM_JOB_ID set, srun steps).
#
#   L1X_IMG=/path/image.sqsh L1X_REPO=/path/repo L1X_OUT=/path/out bash l1x_lockstep_replay.sbatch
#
# env: L1X_SECONDS (each run's workload, default 600), L1X_STEADY (the mix's arguments), L1X_ARGS (extra arguments),
#      L1X_LOG_LEVEL (default info).
set -uo pipefail
IMG=${L1X_IMG:?set L1X_IMG to the container image}
REPO=${L1X_REPO:?set L1X_REPO to the checkout}
OUT=${L1X_OUT:?set L1X_OUT to the results directory}
SECONDS_EACH=${L1X_SECONDS:-600}
STEADY=${L1X_STEADY:---arrival-per-s 0.5 --computed-scale 0.3}
LOG_LEVEL=${L1X_LOG_LEVEL:-info}
mkdir -p "$OUT"
echo "job ${SLURM_JOB_ID:-} node ${SLURM_JOB_NODELIST:-$(hostname)} image $IMG repo $REPO out $OUT"

srun --mpi=none --nodes=1 --ntasks=1 --cpu-bind=none --container-image="$IMG" --no-container-mount-home \
  --container-mounts="$REPO:$REPO,$OUT:$OUT" \
  bash -c 'repo=$0; out=$1; args=$2; steady=$3; log_level=$4; seconds=$5
    export PYTHONDONTWRITEBYTECODE=1
    harness="$repo/tests/microbenchmarks/l1_exclusive/l1x_stress.py"
    rc=0
    lockstep() {  # name, port, engine
      local name=$1 port=$2 engine=$3 pids=()
      for i in 0 1 2 3; do
        echo "$name rank $i: engine $engine, lockstep 4 at 127.0.0.1:$port" > "$out/${name}_r$i.log"
        TLLM_LOG_LEVEL=$log_level python3 "$harness" --device "$i" --src "$repo" --out "$out/${name}_r$i" \
          --workload replay --engine "$engine" --seconds "$seconds" $steady \
          --lockstep-world 4 --lockstep-rank "$i" --lockstep-addr "127.0.0.1:$port" $args \
          >> "$out/${name}_r$i.log" 2>&1 &
        pids+=($!)
      done
      for p in "${pids[@]}"; do wait $p || rc=1; done
      for i in 0 1 2 3; do
        echo "===== $(head -1 "$out/${name}_r$i.log")"
        grep -E "^(PASS|FAIL|OVERALL)" "$out/${name}_r$i.log" || tail -30 "$out/${name}_r$i.log"
      done
    }
    lockstep slots 29571 2
    lockstep mirror 29572 1
    exit $rc' \
  "$REPO" "$OUT" "${L1X_ARGS:-}" "$STEADY" "$LOG_LEVEL" "$SECONDS_EACH" 2>&1 | tee "$OUT/lockstep.log"
rc=${PIPESTATUS[0]}
grep -E "^OVERALL" "$OUT/lockstep.log" || echo "no OVERALL line (crash or timeout; see $OUT/*.log)"
exit "$rc"
