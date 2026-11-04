#!/bin/bash
#SBATCH -A coreai_comparch_inferencex
#SBATCH -p batch-xdr
#SBATCH --nodes=2
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=4
#SBATCH --segment=2
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -t 01:20:00
#SBATCH -J coreai_comparch_inferencex-musesi.tbcg0
#SBATCH -o /lustre/fsw/coreai_comparch_inferencex/minma/sa_muse_trtllm/si_static_1027/_an/dep8_v2/out/lab/tbcg0/%x.%j.out
# T-BCG-0 (DESIGN.md 6.7): the S0 identity of the dep8 target on the real model, 2 nodes x 4 GPUs (one NVLink domain:
# --segment=2, as the srtctl recipes), one MPI rank per GPU. See _tbcg0_identity.py for what runs and is compared.
# Submit with submit_tbcg0.sh (never directly): it makes the two read-only inputs this job mounts and passes
#   LAB = git-archive export of the lab commit (tests/ only; this script and the harness run from it),
#   V2T = tools/tree_check.sh export of the stage tag (modeling_v2 package + the two declared engine files).
# Recipe: configs/$ARM.yaml (default dep8v2s0_gen): its engine args (modeling_v2: require) and its whole environment
# (r2 model env, MUSESPARK_OPEN_FUSED_PREATTN unset), the arm's cache paths redirected to this job's directory.
# Output: out/lab/tbcg0/job_<id>/{rank<k>.log,rank<k>.json,summary.json,summary.txt,env.sh,exit.txt}.
set -uo pipefail
R=/lustre/fsw/coreai_comparch_inferencex/minma/sa_muse_trtllm/si_static_1027
V=$R/_an/dep8_v2
LAB=${LAB:?run submit_tbcg0.sh}; V2T=${V2T:?run submit_tbcg0.sh}; LABSHA=${LABSHA:-?}; STAGE=${STAGE:-v2s0}
ARM=${ARM:-dep8v2s0_gen}; RECIPE=$R/configs/$ARM.yaml
SEEDJ=$R/cache/_tuned/dep8_${STAGE}_seed.json
IMG=/lustre/fsw/coreai_comparch_trtllm/xiaow/mso-hcv3midc-20261026/images/tensorrt-llm-musespark-open-mso-hcv3midc-clean-fc6d7acc84-sm103-sm107-aarch64.sqsh
MODEL=$(awk '/^model:/{m=1;next} m&&/^  path:/{print $2; exit}' $RECIPE)
OUT=$V/out/lab/tbcg0/job_${SLURM_JOB_ID}; mkdir -p $OUT/cache/home
H=$LAB/tests/unittest/_torch/modeling_v2/models/musespark_open/muse_spark_open_816b_a42b_nvfp4__sm_107__dep8/lab
SITE=/usr/local/lib/python3.12/dist-packages; PKG=tensorrt_llm/_torch/_experimental/modeling_v2
PX=tensorrt_llm/_torch/pyexecutor
cp $SEEDJ $OUT/cache/final-autotuner.json
# IPv4: `getent hosts` answers the compute nodes' IPv6 link-local address first (958950 / 959209 ran with fe80::...)
HEAD=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -1); HEADIP=$(getent ahostsv4 $HEAD | awk '{print $1; exit}')
[ -n "$HEADIP" ] || { echo "no IPv4 address for $HEAD"; exit 2; }
{ printf 'job %s nodes %s\nlab commit %s (%s)\nstage %s export %s (%s)\nrecipe %s\nmodel %s\nseed %s\n' \
    "$SLURM_JOB_ID" "$SLURM_JOB_NODELIST" "$LABSHA" "$LAB" "$STAGE" "$V2T" "$(cat $V2T/TREE_COMMIT)" "$RECIPE" "$MODEL" \
    "$SEEDJ"; md5sum $RECIPE $SEEDJ; } | tee $OUT/meta.txt
MM="/lustre:/lustre,$MODEL:/model:ro,$V2T/$PKG:$SITE/$PKG:ro"
MM="$MM,$V2T/$PX/runtime_hooks.py:$SITE/$PX/runtime_hooks.py:ro,$V2T/$PX/py_executor.py:$SITE/$PX/py_executor.py:ro"
CT=(--container-image=$IMG --no-container-mount-home)
# the recipe's environment, then the job's own variables
srun -N1 -n1 --overlap "${CT[@]}" --container-mounts=/lustre:/lustre \
  bash -c "PYTHONDONTWRITEBYTECODE=1 python3 $H/_tbcg0_identity.py --emit-env $RECIPE $R/cache/$ARM $OUT/cache" \
  > $OUT/env.sh || { echo "env emission failed"; exit 2; }
cat >> $OUT/env.sh <<EOF
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=$OUT/cache/home
export TBCG0_OUT=$OUT TBCG0_RECIPE=$RECIPE TBCG0_MODEL=/model TBCG0_TREE_COMMIT='$(cat $V2T/TREE_COMMIT)'
export TBCG0_PREFIX_CASES=${TBCG0_PREFIX_CASES:-1}
export MASTER_ADDR=$HEADIP MASTER_PORT=29500 HEAD_NODE_IP=$HEADIP TRTLLM_EPLB_SHM_NAME=moe_shared_tbcg0_${SLURM_JOB_ID}
EOF
grep -q FUSED_PREATTN=1 $OUT/env.sh && { echo "FUSED_PREATTN set in env.sh"; exit 2; }
# host setup of the arms (memory clock lock); bit identity does not depend on it
srun -N2 --ntasks-per-node=1 --overlap bash -c 'sudo -n nvidia-smi -lmc 4752,4752 | tail -1' || true
trap 'srun -N2 --ntasks-per-node=1 --overlap bash -c "sudo -n nvidia-smi -rmc | tail -1" || true' EXIT
srun -N2 --ntasks-per-node=4 --mpi=pmix --cpu-bind=none "${CT[@]}" --container-mounts=$MM --output=$OUT/rank%t.log \
  bash -c "source $OUT/env.sh && mkdir -p \$HOME && cd $OUT && exec python3 $H/_tbcg0_identity.py"
rc=$?
echo "srun exit=$rc" | tee $OUT/exit.txt
grep -h '^RESULT\|^VERDICT' $OUT/rank0.log > $OUT/summary.txt 2>/dev/null || true
grep -l 'WATCHDOG\|EXCEPTION' $OUT/rank*.log >> $OUT/exit.txt 2>/dev/null || true
grep -h '^VERDICT' $OUT/summary.txt || echo "no verdict (see rank logs)"
# tidy: JIT/compile caches of this job (the autotuner file it read stays as a record)
find $OUT/cache -mindepth 1 -maxdepth 1 ! -name final-autotuner.json -exec rm -rf {} + 2>/dev/null || true
find $OUT -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
exit $rc
