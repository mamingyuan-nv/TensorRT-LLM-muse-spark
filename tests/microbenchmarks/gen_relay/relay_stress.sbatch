#!/bin/bash
#SBATCH --account=coreai_comparch_inferencex
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:15:00
#SBATCH --job-name=relay-stress
#
# Store churn stress of the gen relay path (relay_stress.py) on one node, inside the container: a Mooncake master
# with the production flags, segments sized like one node's production share (STRESS_PROCS clients x
# STRESS_SEGMENT_GIB, like context ranks, plus one STRESS_DONOR_GIB donor, like a generation node), the real pool
# evictor with lease-first eviction and its relay socket, the master-metrics monitor, and the clients playing context
# and generation ranks at the production rate. No GPU is used.
#
#   GR_IMG=/path/image.sqsh GR_REPO=/path/TensorRT-LLM-genrelay GR_OUT=/path/out sbatch [-q interactive] relay_stress.sbatch
#
# env: GR_IMG (image, required; e3714720ae = this branch's base), GR_REPO (this checkout, required: its mooncake_store
#      package is grafted over the image's), GR_OUT (results dir), GR_S1 (S1 per-request table: measured decode
#      times and prompt sizes; default the H1a one), STRESS_SECONDS (workload, default 3000), STRESS_STEADY_S (gates
#      use the time after this, default 900), STRESS_PROCS (clients, default 4), STRESS_LANES (lanes in all, default
#      80 = 2.4 completions/s, the 12-node share of c840), STRESS_SEGMENT_GIB (per client, default 96 = a context
#      rank), STRESS_DONOR_GIB (default 256; 0 none), STRESS_HIGH / STRESS_LOW (evictor watermarks, default
#      0.95 / 0.94 as the gen relay e2e), STRESS_INTERVAL (evictor pass, default 0.1 s), STRESS_BUDGET_GIBPS (relay budget,
#      default 0 = none), STRESS_TARGET_GIBPS (relay rate the run must reach, default 4.7 =
#      87.7 GiB/s / 12 nodes x 0.64:
#      leases are first swept 10 s after their grant, once the master read lease of their own save lapsed).
# Master-rate variant (the whole cluster's op rate through one master, ~90k 1 MiB puts/s, pessimistic per segment):
#   STRESS_PROCS=12 STRESS_LANES=960 STRESS_SEGMENT_GIB=40 STRESS_TARGET_GIBPS=88 sbatch relay_stress.sbatch
# Result: $GR_OUT/SUMMARY.txt (PASS/FAIL gates, OVERALL), master.log, evictor.log, monitor.tsv, client*.{log,json*}.
set -uo pipefail
IMG=${GR_IMG:?set GR_IMG to the container image}
REPO=${GR_REPO:?set GR_REPO to the TensorRT-LLM checkout with connectors/mooncake_store/gen_relay.py}
OUT=${GR_OUT:-$REPO/relay_stress_runs/${SLURM_JOB_ID:-local}}
S1=${GR_S1:-/scratch/fsw/portfolios/coreai/projects/coreai_comparch_inferencex/users/minma/sa_muse_trtllm/experiments/20261116_muse_spark_repro/analysis_kv_reuse/lease_relay/out/s1_H1a.req.tsv.gz}
mkdir -p "$OUT"
echo "job ${SLURM_JOB_ID:-} node ${SLURM_JOB_NODELIST:-$(hostname)} image $IMG repo $REPO ($(git -C "$REPO" rev-parse --short HEAD 2>/dev/null)) out $OUT"

srun --mpi=none --ntasks=1 --cpu-bind=none --container-image="$IMG" --no-container-mount-home \
  --container-mounts="$REPO:$REPO,$OUT:$OUT,$(dirname "$S1"):$(dirname "$S1"):ro" \
  bash -c '
set -uo pipefail
repo=$0; out=$1; s1=$2
SECONDS_RUN=${STRESS_SECONDS:-3000}; STEADY=${STRESS_STEADY_S:-900}; NP=${STRESS_PROCS:-4}; LANES=${STRESS_LANES:-80}
SEG=${STRESS_SEGMENT_GIB:-96}; DONOR=${STRESS_DONOR_GIB:-256}; HIGH=${STRESS_HIGH:-0.95}; LOW=${STRESS_LOW:-0.94}
INTERVAL=${STRESS_INTERVAL:-0.1}; BUDGET=${STRESS_BUDGET_GIBPS:-0}; TARGET=${STRESS_TARGET_GIBPS:-4.7}
S=$repo/tests/microbenchmarks/gen_relay/relay_stress.py
IP=$(hostname -I 2>/dev/null | awk "{print \$1}"); [ -n "$IP" ] || IP=$(python3 -c "import socket; print(socket.gethostbyname(socket.gethostname()))")
export MC_GID_INDEX=3 MC_ENABLE_DEST_DEVICE_AFFINITY=1 GLOG_logtostderr=1 PYTHONUNBUFFERED=1 TLLM_LOG_LEVEL=INFO
RAILS=rdma_vf_rail0,rdma_vf_rail1,rdma_vf_rail2,rdma_vf_rail3
cat /proc/meminfo | head -3 > $out/node_meminfo.txt
# 1. the master, with the recipes flags (memory_allocator default: offset)
mooncake_master --port=8700 --enable_http_metadata_server=true --http_metadata_server_port=8701 --rpc_thread_num=16 \
  --enable_metric_reporting=true --metrics_port=8702 --default_kv_lease_ttl=10000 \
  --eviction_high_watermark_ratio=0.995 --eviction_ratio=0.01 > $out/master.log 2>&1 &
MASTER=$!
for i in $(seq 1 120); do (echo > /dev/tcp/127.0.0.1/8700) 2>/dev/null && break; sleep 1; done
echo "$IP:8700 ${SLURM_JOB_ID:-}" > $out/master.addr
cat > $out/mc.json <<JSON
{"metadata_server": "P2PHANDSHAKE", "master_server_address": "$IP:8700", "protocol": "rdma",
 "device_name": "$RAILS", "global_segment_size": "${SEG}GiB", "local_buffer_size": "1GiB", "role": "both",
 "namespace": "relay-stress", "model_key": "relay-stress-model", "transfer_batch_size": 512,
 "stage_through_host": true}
JSON
# 2. a donor segment (a generation node lends its DRAM the same way)
if [ "$DONOR" -gt 0 ]; then
  MOONCAKE_MASTER=$IP:8700 MOONCAKE_PROTOCOL=rdma MOONCAKE_TE_META_DATA_SERVER=P2PHANDSHAKE MOONCAKE_LOCAL_BUFFER_SIZE=1GB \
  MOONCAKE_OFFLOAD_ENABLED=false MOONCAKE_LOCAL_HOSTNAME=$IP MOONCAKE_DEVICE=$RAILS MOONCAKE_GLOBAL_SEGMENT_SIZE=${DONOR}GB \
    python3 -m mooncake.mooncake_store_service --port 8810 > $out/donor.log 2>&1 &
  DONOR_PID=$!
fi
# 3. the evictor (this checkout), lease-first, with its relay socket
python3 $S --role evictor --src $repo -- --bind=tcp://0.0.0.0:8720 --address-file=$out/evictor.addr \
  --metrics=http://127.0.0.1:8702/metrics --config=$out/mc.json --high=$HIGH --low=$LOW --interval=$INTERVAL \
  --relay-bind=tcp://0.0.0.0:8721 --relay-address-file=$out/relay.addr --lease-budget-gibps=$BUDGET \
  --lease-ttl-s=1800 --lease-min-age-s=10 --relay-liveness-s=30 > $out/evictor.log 2>&1 &
EVICTOR=$!
for i in $(seq 1 300); do [ -s $out/relay.addr ] && [ -s $out/evictor.addr ] && break; sleep 1; done
EV=$(awk "{print \$1}" $out/evictor.addr); RL=$(awk "{print \$1}" $out/relay.addr)
echo "master $IP:8700 evictor $EV relay $RL; $NP clients x $SEG GiB + donor $DONOR GiB; lanes $LANES; $SECONDS_RUN s"
# 4. the monitor and the clients
python3 $S --role monitor --out $out --seconds $SECONDS_RUN --warmup-s 60 > $out/monitor.log 2>&1 &
MON=$!
pids=()
for i in $(seq 0 $((NP - 1))); do
  python3 $S --role client --src $repo --out $out --proc $i --lanes $(( (LANES + NP - 1 - i) / NP )) \
    --seconds $SECONDS_RUN --warmup-s 60 --segment-gib $SEG --config $out/mc.json --evictor $EV --relay $RL \
    --s1 $s1 --seed 1 > $out/client$i.log 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait $p || rc=1; done
sleep 35  # the evictor last 30-s line
kill $MON $EVICTOR ${DONOR_PID:-} 2>/dev/null; sleep 2; kill $MASTER 2>/dev/null
python3 $S --role summary --out $out --steady-after-s $STEADY --high $HIGH --low $LOW --target-relay-gibps $TARGET || rc=1
exit $rc
' "$REPO" "$OUT" "$S1" 2>&1 | tee "$OUT/stress.log"
rc=${PIPESTATUS[0]}
grep -E "^OVERALL" "$OUT/SUMMARY.txt" 2>/dev/null || echo "no OVERALL line (crash or timeout; see $OUT/*.log)"
exit "$rc"
