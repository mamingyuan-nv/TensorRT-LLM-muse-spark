#!/bin/bash
#SBATCH --account=coreai_comparch_inferencex
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:40:00
#SBATCH --job-name=xfer-contention
#
# Single-node reproduction of "the gen relay slows the context -> generation KV transfers" (xfer_contention.py): a
# Mooncake master and a 128 GiB host-memory donor segment on this node, the generation rank on GPU 0 (9 GiB receive
# region with JIT grants, scatter on a legacy blocking stream, the real GenRelay putting over RDMA to the donor) and
# three context senders on GPUs 1-3 writing KV with NIXL/UCX (the recipe's UCX transports). Phases baseline / old
# (761be623f2's relay settings) / new (this branch) / old-copy-only / old-put-only / baseline, 120 s each (~16 min).
#
# As a batch job:      GR_IMG=/path/image.sqsh GR_REPO=/path/TensorRT-LLM-genrelay GR_OUT=/path/out sbatch xfer_contention.sbatch
# In a held allocation: GR_IMG=... GR_REPO=... GR_OUT=... XC_JOBID=<held job id> [XC_NODE=<node>] bash xfer_contention.sbatch
#                      (or plain `bash xfer_contention.sbatch` from inside an salloc shell)
#
# env: GR_IMG, GR_REPO (required; GR_REPO's mooncake_store package is grafted over the image's), GR_OUT;
#      XC_PHASES, XC_PHASE_S (120), XC_XFER_RATE (1.5 transfers/s into the generation rank), XC_RELAY_GIBPS (2.0),
#      XC_DONOR_GIB (128); UCX: XC_UCX_TLS (recipe: cuda_ipc,cuda_copy,sm,self,tcp), XC_UCX_MNNVL (y),
#      XC_UCX_NET_DEVICES (eth0). Transport variant through the NICs: XC_UCX_TLS=rc,cuda_copy,sm,self XC_UCX_NET_DEVICES=rdma_vf_rail0:1
# Result: $GR_OUT/SUMMARY.txt (PASS/FAIL gates, OVERALL), gen.log, ctx{1,2,3}.log, ctx*.jsonl, schedule.json, master.log.
set -uo pipefail
IMG=${GR_IMG:?set GR_IMG to the container image}
REPO=${GR_REPO:?set GR_REPO to the TensorRT-LLM checkout with tests/microbenchmarks/gen_relay/xfer_contention.py}
OUT=${GR_OUT:-$REPO/xfer_contention_runs/${SLURM_JOB_ID:-${XC_JOBID:-local}}}
mkdir -p "$OUT"
STEP="--mpi=none --ntasks=1 --nodes=1 --cpu-bind=none"
[ -n "${XC_JOBID:-}" ] && STEP="$STEP --jobid=$XC_JOBID --overlap"
[ -n "${XC_NODE:-}" ] && STEP="$STEP --nodelist=$XC_NODE"
echo "xfer-contention: job ${XC_JOBID:-${SLURM_JOB_ID:-}} image $IMG repo $REPO ($(git -C "$REPO" rev-parse --short HEAD 2>/dev/null)) out $OUT"

srun $STEP --container-image="$IMG" --no-container-mount-home --container-mounts="$REPO:$REPO,$OUT:$OUT" \
  --export=ALL bash -c '
set -uo pipefail
repo=$0; out=$1
X=$repo/tests/microbenchmarks/gen_relay/xfer_contention.py
PHASES=${XC_PHASES:-baseline,old,new,old-copy-only,old-put-only,baseline}; PHASE_S=${XC_PHASE_S:-120}
RATE=${XC_XFER_RATE:-1.5}; RELAY=${XC_RELAY_GIBPS:-2.0}; DONOR=${XC_DONOR_GIB:-128}
IP=$(hostname -I 2>/dev/null | awk "{print \$1}"); [ -n "$IP" ] || IP=$(python3 -c "import socket; print(socket.gethostbyname(socket.gethostname()))")
RAILS=rdma_vf_rail0,rdma_vf_rail1,rdma_vf_rail2,rdma_vf_rail3
export MC_GID_INDEX=3 MC_ENABLE_DEST_DEVICE_AFFINITY=1 GLOG_logtostderr=1 PYTHONUNBUFFERED=1 TLLM_LOG_LEVEL=INFO
# the KV transfer transports of the recipe (K4 / K4R ctx and gen workers)
export UCX_TLS=${XC_UCX_TLS:-cuda_ipc,cuda_copy,sm,self,tcp} UCX_CUDA_IPC_ENABLE_MNNVL=${XC_UCX_MNNVL:-y}
export UCX_NET_DEVICES=${XC_UCX_NET_DEVICES:-eth0} UCX_RNDV_SCHEME=put_zcopy UCX_RNDV_THRESH=8388608
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_MODULE_LOADING=EAGER
nvidia-smi --query-gpu=index,name,memory.used --format=csv > $out/gpus.txt 2>&1
env | grep -E "^(UCX|MC|PYTORCH|CUDA)_" | sort > $out/env.txt
# 1. the master: it evicts on its own here (no pool evictor: the relay keys cycle and old ones must go)
mooncake_master --port=8700 --enable_http_metadata_server=true --http_metadata_server_port=8701 --rpc_thread_num=16 \
  --default_kv_lease_ttl=1000 --eviction_high_watermark_ratio=0.9 --eviction_ratio=0.2 > $out/master.log 2>&1 &
MASTER=$!
for i in $(seq 1 120); do (echo > /dev/tcp/127.0.0.1/8700) 2>/dev/null && break; sleep 1; done
cat > $out/mc.json <<JSON
{"metadata_server": "P2PHANDSHAKE", "master_server_address": "$IP:8700", "protocol": "rdma",
 "device_name": "$RAILS", "global_segment_size": "1GiB", "local_buffer_size": "1GiB", "role": "both",
 "namespace": "xfer-contention", "model_key": "relay-func-model", "transfer_batch_size": 512,
 "stage_through_host": true}
JSON
# 2. the donor segment the relay puts into (a node lending its DRAM, as the e2e donors do)
MOONCAKE_MASTER=$IP:8700 MOONCAKE_PROTOCOL=rdma MOONCAKE_TE_META_DATA_SERVER=P2PHANDSHAKE MOONCAKE_LOCAL_BUFFER_SIZE=1GB \
MOONCAKE_OFFLOAD_ENABLED=false MOONCAKE_LOCAL_HOSTNAME=$IP MOONCAKE_DEVICE=$RAILS MOONCAKE_GLOBAL_SEGMENT_SIZE=${DONOR}GB \
  python3 -m mooncake.mooncake_store_service --port 8810 > $out/donor.log 2>&1 &
DONOR_PID=$!
sleep 15
# 3. the generation rank (GPU 0) and the three context senders (GPUs 1-3)
python3 $X --role gen --src $repo --out $out --config $out/mc.json --phases $PHASES --phase-s $PHASE_S \
  --relay-gibps $RELAY > $out/gen.log 2>&1 &
GEN=$!
pids=()
for k in 1 2 3; do
  python3 $X --role ctx --src $repo --out $out --sender $k --senders 3 --xfer-rate $RATE > $out/ctx$k.log 2>&1 &
  pids+=($!)
done
wait $GEN; rc=$?
for p in "${pids[@]}"; do wait $p || rc=1; done
kill $DONOR_PID 2>/dev/null; sleep 1; kill $MASTER 2>/dev/null
python3 $X --role summary --out $out || rc=1
exit $rc
' "$REPO" "$OUT" 2>&1 | tee "$OUT/xfer_contention.log"
rc=${PIPESTATUS[0]}
grep -E "^OVERALL" "$OUT/SUMMARY.txt" 2>/dev/null || echo "no OVERALL line (crash or timeout; see $OUT/*.log)"
exit "$rc"
