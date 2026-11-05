#!/bin/bash
# Incremental C++ rebuild of TRT-LLM fc6d7acc84 in the original build container (copy of cpp_rebuild's script with
# W = the E1/E2 work dir). Our tree copy is mounted at xiaow's original absolute path, so the absolute paths baked into
# cpp/build resolve to it. Args: $1 make targets, $2 tag (output dir name).
set -uo pipefail
XPATH=/lustre/fsw/coreai_comparch_trtllm/xiaow/mso-hcv3midc-20261026/source/TensorRT-LLM
W=/lustre/fsw/coreai_comparch_inferencex/minma/sa_muse_trtllm/rebuild_fc6d_e1e2
TARGETS=${1:-"tensorrt_llm th_common"}
TAG=${2:-nochange}
test -f "$XPATH/.MINMA_REBUILD_COPY_MARKER" || { echo "FATAL: $XPATH is not our copy"; exit 3; }
test "$(readlink -f $XPATH/cpp/build/CMakeCache.txt)" != "" || exit 4
echo "node: $(hostname) cpus: $(nproc) targets: $TARGETS tag: $TAG"
cd "$XPATH/cpp/build" || exit 4
export PATH=/usr/local/cuda/bin:$PATH
nvcc --version | tail -1; c++ --version | head -1; cmake --version | head -1
md5sum tensorrt_llm/libtensorrt_llm.so tensorrt_llm/thop/libth_common.so | sed 's/^/before: /'
log="$W/logs/make-$TAG-${SLURM_JOB_ID:-x}.log"
t0=$(date +%s%N)
make -j"$(nproc)" $TARGETS > "$log" 2>&1; rc=$?
t1=$(date +%s%N)
echo "MAKE rc=$rc wall_ms=$(( (t1 - t0) / 1000000 )) compiled=$(grep -c 'Building' "$log") linked=$(grep -c 'Linking' "$log") warnings=$(grep -c 'warning:' "$log")"
grep -E 'Building|Linking|error|warning:' "$log" | head -60
[ $rc -eq 0 ] || exit 5
md5sum tensorrt_llm/libtensorrt_llm.so tensorrt_llm/thop/libth_common.so | sed 's/^/after: /'
mkdir -p "$W/out/$TAG"
cp -p tensorrt_llm/libtensorrt_llm.so tensorrt_llm/thop/libth_common.so "$W/out/$TAG/"
( cd "$W/out/$TAG" && md5sum *.so > MD5SUMS )
echo "BUILD-OK $TAG"
