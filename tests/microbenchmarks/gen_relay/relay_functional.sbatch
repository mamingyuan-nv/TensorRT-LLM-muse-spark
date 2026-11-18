#!/bin/bash
#SBATCH --account=coreai_comparch_inferencex
#SBATCH --partition=batch
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:45:00
#SBATCH --job-name=relay-func
#
# Two-node functional test of the gen relay (relay_functional.py): node 1 runs the Mooncake master (recipe flags), the
# real pool evictor with its relay socket and the context role (it mounts the 64 GiB pool segment); node 0 runs the
# generation role on GPU 0 with the real GenRelay (CUDA copies into a pinned ring, puts over RDMA to node 1). Lease ->
# lease-first eviction -> relay -> byte-for-byte read-back, an id mix-up, a context hit during a lease, a lease never
# released (expires after FUNC_LEASE_TTL_S), and the host time the relay adds per emulated decode step. The evictor
# runs at 0.9 / 0.85, 0.1-s passes: the relays put ~30 GiB back into a full 64 GiB pool within seconds, a burst the
# production watermarks (0.97 / 0.965 of ~9 TiB, spread over the fleet) never see in one segment.
#
#   GR_IMG=/path/image.sqsh GR_REPO=/path/TensorRT-LLM-genrelay GR_OUT=/path/out sbatch [-q interactive] relay_functional.sbatch
#
# env: GR_IMG, GR_REPO (required), GR_OUT; FUNC_SEGMENT_GIB (64), FUNC_RING_GIB (8), FUNC_HOLD_MAX_S (10),
#      FUNC_LEASE_TTL_S (240; must outlast storing + pressure + relays: job 1982223 used 120 and its leases expired
#      during a 600-s pressure phase).
# Result: $GR_OUT/ctx_RESULT.txt and gen_RESULT.txt (PASS/FAIL lines, OVERALL), master.log, evictor.log, ctx.log, gen.log.
set -uo pipefail
IMG=${GR_IMG:?set GR_IMG to the container image}
REPO=${GR_REPO:?set GR_REPO to the TensorRT-LLM checkout with connectors/mooncake_store/gen_relay.py}
OUT=${GR_OUT:-$REPO/relay_functional_runs/${SLURM_JOB_ID:-local}}
mkdir -p "$OUT"
NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
GEN_NODE=${NODES[0]}; CTX_NODE=${NODES[1]}
echo "job $SLURM_JOB_ID gen node $GEN_NODE ctx node $CTX_NODE image $IMG repo $REPO ($(git -C "$REPO" rev-parse --short HEAD 2>/dev/null)) out $OUT"
SEG=${FUNC_SEGMENT_GIB:-64}; RING=${FUNC_RING_GIB:-8}; HOLD=${FUNC_HOLD_MAX_S:-10}; TTL=${FUNC_LEASE_TTL_S:-240}
COMMON="--mpi=none --ntasks=1 --nodes=1 --cpu-bind=none --container-image=$IMG --no-container-mount-home --container-mounts=$REPO:$REPO,$OUT:$OUT"
F=$REPO/tests/microbenchmarks/gen_relay/relay_functional.py
S=$REPO/tests/microbenchmarks/gen_relay/relay_stress.py

srun $COMMON --nodelist="$CTX_NODE" bash -c '
set -uo pipefail
out=$0; F=$1; S=$2; repo=$3; seg=$4; ttl=$5
IP=$(hostname -I 2>/dev/null | awk "{print \$1}"); [ -n "$IP" ] || IP=$(python3 -c "import socket; print(socket.gethostbyname(socket.gethostname()))")
export MC_GID_INDEX=3 MC_ENABLE_DEST_DEVICE_AFFINITY=1 GLOG_logtostderr=1 PYTHONUNBUFFERED=1 TLLM_LOG_LEVEL=INFO
mooncake_master --port=8700 --enable_http_metadata_server=true --http_metadata_server_port=8701 --rpc_thread_num=16 \
  --enable_metric_reporting=true --metrics_port=8702 --default_kv_lease_ttl=10000 \
  --eviction_high_watermark_ratio=0.995 --eviction_ratio=0.01 > $out/master.log 2>&1 &
MASTER=$!
for i in $(seq 1 120); do (echo > /dev/tcp/127.0.0.1/8700) 2>/dev/null && break; sleep 1; done
cat > $out/mc.json <<JSON
{"metadata_server": "P2PHANDSHAKE", "master_server_address": "$IP:8700", "protocol": "rdma",
 "device_name": "rdma_vf_rail0,rdma_vf_rail1,rdma_vf_rail2,rdma_vf_rail3", "global_segment_size": "${seg}GiB",
 "local_buffer_size": "1GiB", "role": "both", "namespace": "relay-func", "model_key": "relay-func-model",
 "transfer_batch_size": 512, "stage_through_host": true}
JSON
python3 $S --role evictor --src $repo -- --bind=tcp://0.0.0.0:8720 --address-file=$out/evictor.addr \
  --metrics=http://127.0.0.1:8702/metrics --config=$out/mc.json --high=0.9 --low=0.85 --interval=0.1 \
  --relay-bind=tcp://0.0.0.0:8721 --relay-address-file=$out/relay.addr --lease-ttl-s=$ttl --lease-min-age-s=10 \
  > $out/evictor.log 2>&1 &
EVICTOR=$!
for i in $(seq 1 300); do [ -s $out/relay.addr ] && break; sleep 1; done
python3 $F --role ctx --src $repo --out $out --config $out/mc.json --evictor-addr $out/evictor.addr \
  --relay-addr $out/relay.addr --evictor-log $out/evictor.log --segment-gib $seg --lease-ttl-s $ttl > $out/ctx.log 2>&1
rc=$?
sleep 5; kill $EVICTOR; sleep 1; kill $MASTER
exit $rc
' "$OUT" "$F" "$S" "$REPO" "$SEG" "$TTL" &
CTX=$!

for i in $(seq 1 600); do [ -s "$OUT/relay.addr" ] && [ -s "$OUT/mc.json" ] && break; sleep 1; done
srun $COMMON --nodelist="$GEN_NODE" bash -c '
export MC_GID_INDEX=3 MC_ENABLE_DEST_DEVICE_AFFINITY=1 GLOG_logtostderr=1 PYTHONUNBUFFERED=1 TLLM_LOG_LEVEL=INFO
python3 $1 --role gen --src $2 --out $0 --config $0/mc.json --relay-addr $0/relay.addr --ring-gib $3 --hold-max-s $4 \
  > $0/gen.log 2>&1' "$OUT" "$F" "$REPO" "$RING" "$HOLD"
GEN_RC=$?
wait $CTX; CTX_RC=$?
for r in gen ctx; do echo "===== $r"; grep -E "^(PASS|FAIL|INFO|OVERALL)" "$OUT/${r}_RESULT.txt" 2>/dev/null || tail -40 "$OUT/$r.log"; done
grep -h "gen relay rank" "$OUT/gen.log" | tail -2
exit $(( GEN_RC || CTX_RC ))
