#!/bin/bash
#SBATCH --account=coreai_comparch_inferencex
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --job-name=l1x-stress
#
# GPU stress test of the Mooncake store L1-exclusive pre-save (l1x_stress.py): one container task on one node, one
# independent process per GPU. GPU 0..NP-1 run the plain workload (every pre-saved object verified byte for byte, no
# guard drop allowed); with L1X_INJECT_GPU set, that GPU runs with L1X_INJECT (default stale:64) and must see the guard
# drop what was injected while no wrong object reaches the store.
#
#   L1X_IMG=/path/image.sqsh L1X_REPO=/path/TensorRT-LLM-l1excl sbatch [-A acct] [-p part] l1x_stress.sbatch
#
# env: L1X_IMG (container image, required), L1X_REPO (this checkout on storage the node mounts, required),
#      L1X_NP (processes = GPUs, default 4), L1X_ARGS (extra l1x_stress.py arguments for every process),
#      L1X_INJECT_GPU (default 3; '' for none), L1X_INJECT (default stale:64), L1X_OUT (results dir),
#      L1X_LOG_LEVEL (TLLM_LOG_LEVEL of the processes, default info: the pre-saver's 30 s lines with per-phase times).
# The image needs no rebuild: the script grafts this checkout's mooncake_store package onto the installed tensorrt_llm.
# Result: $L1X_OUT/stress.log ends with one OVERALL line per process; $L1X_OUT/gpu<i>.json and gpu<i>.log per process.
set -uo pipefail
IMG=${L1X_IMG:?set L1X_IMG to the container image}
REPO=${L1X_REPO:?set L1X_REPO to the TensorRT-LLM checkout with connectors/mooncake_store/l1_exclusive.py}
NP=${L1X_NP:-4}
INJECT_GPU=${L1X_INJECT_GPU-3}
INJECT=${L1X_INJECT:-stale:64}
LOG_LEVEL=${L1X_LOG_LEVEL:-info}
OUT=${L1X_OUT:-$REPO/l1x_stress_runs/${SLURM_JOB_ID:-local}}
mkdir -p "$OUT"
echo "job ${SLURM_JOB_ID:-} node ${SLURM_JOB_NODELIST:-$(hostname)} image $IMG repo $REPO processes $NP inject gpu '$INJECT_GPU' ($INJECT) out $OUT"

srun --mpi=none --ntasks=1 --cpu-bind=none --container-image="$IMG" --no-container-mount-home \
  --container-mounts="$REPO:$REPO,$OUT:$OUT" \
  bash -c 'np=$0; repo=$1; out=$2; args=$3; inject_gpu=$4; inject=$5; log_level=$6
    pids=()
    for i in $(seq 0 $((np - 1))); do
      extra=""
      if [ -n "$inject_gpu" ] && [ "$i" = "$inject_gpu" ]; then extra="--inject $inject"; fi
      TLLM_LOG_LEVEL=$log_level python3 "$repo/tests/microbenchmarks/l1_exclusive/l1x_stress.py" \
        --device "$i" --src "$repo" --out "$out" $args $extra > "$out/gpu$i.log" 2>&1 &
      pids+=($!)
    done
    rc=0
    for i in "${!pids[@]}"; do wait "${pids[$i]}" || rc=1; done
    for i in $(seq 0 $((np - 1))); do
      echo "===== gpu $i"; grep -E "^(PASS|FAIL|report|OVERALL)" "$out/gpu$i.log" || tail -30 "$out/gpu$i.log"
      grep -c "L1-exclusive: eviction" "$out/gpu$i.log" | sed "s/^/interval lines: /"
    done
    exit $rc' \
  "$NP" "$REPO" "$OUT" "${L1X_ARGS:-}" "$INJECT_GPU" "$INJECT" "$LOG_LEVEL" 2>&1 | tee "$OUT/stress.log"
rc=${PIPESTATUS[0]}
grep -E "^OVERALL" "$OUT/stress.log" || echo "no OVERALL line (crash or timeout; see $OUT/gpu*.log)"
exit "$rc"
