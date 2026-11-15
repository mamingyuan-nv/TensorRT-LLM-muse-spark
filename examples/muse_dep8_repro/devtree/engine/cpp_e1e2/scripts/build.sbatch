#!/bin/bash
#SBATCH -A coreai_comparch_inferencex
#SBATCH -p batch-xdr
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 01:00:00
#SBATCH -J coreai_comparch_inferencex-musesi.e1e2_build
#SBATCH -o /lustre/fsw/coreai_comparch_inferencex/minma/sa_muse_trtllm/rebuild_fc6d_e1e2/logs/build-%j.out
# STAGES (';'-separated): copy  -> copy the cpp_rebuild tree (skipped if our marker exists)
#                         pristine -> restore pristine fmhaKernels.h, make, compare md5 with the image libs (tag pristine)
#                         patch -> apply KD/PATCH.diff (E1+E2), make (tag $TAG, default e1e2_v1)
set -uo pipefail
WE=/lustre/fsw/coreai_comparch_inferencex/minma/sa_muse_trtllm/rebuild_fc6d_e1e2
# KD = this directory (the export's engine/cpp_e1e2: scripts/ and PATCH.diff); set it when submitting, e.g.
#   KD=<export>/engine/cpp_e1e2 sbatch <export>/engine/cpp_e1e2/scripts/build.sbatch
# P = the pristine image source tree the patch applies to (an input, not part of the export).
KD=${KD:?set KD to the engine/cpp_e1e2 directory of the export}
P=${P:-/lustre/fsw/coreai_comparch_inferencex/minma/sa_muse_trtllm/si_static_1027/_an/dep8_r1/tooling/pristine_src/source/TensorRT-LLM}
XPATH=/lustre/fsw/coreai_comparch_trtllm/xiaow/mso-hcv3midc-20261026/source/TensorRT-LLM
BASE=/lustre/fsw/coreai_comparch_trtllm/mguzek/images/artifactory.nvidia.com+sw-tensorrt-llm-docker-local+tensorrt-llm+pytorch-26.09-py3-sbsa-ubuntu24.04-skip-tritondevel-202610050217-19679.sqsh
STAGES=${STAGES:-copy;pristine;patch}
TAG=${TAG:-e1e2_v1}
mkdir -p /raid/scratch/$USER-$SLURM_JOB_ID/data && export ENROOT_DATA_PATH=/raid/scratch/$USER-$SLURM_JOB_ID/data
EDITED="cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/storage/config.cpp cpp/tensorrt_llm/thop/attentionOp.cpp cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/fmhaKernels.h"
build() {  # tag
  cp -p $KD/scripts/build-in-container.sh $WE/scripts/build-in-container.sh || return 1
  srun --ntasks=1 --container-image=$BASE --container-remap-root --container-writable --no-container-mount-home \
    --container-mounts=$WE/TensorRT-LLM:$XPATH,$WE:$WE \
    bash $WE/scripts/build-in-container.sh "tensorrt_llm th_common" "$1"
}
echo "job $SLURM_JOB_ID node $(hostname) stages $STAGES start $(date -Is)"
IFS=';' read -ra ST <<< "$STAGES"
for s in "${ST[@]}"; do
  echo "=== stage $s $(date +%T)"
  case $s in
    copy)
      if [ -f $WE/TensorRT-LLM/.MINMA_REBUILD_COPY_MARKER ]; then echo "copy exists, skipped"; else bash $KD/scripts/copy_tree.sh || exit 11; fi ;;
    pristine)
      f=cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/fmhaKernels.h
      cmp -s $P/$f $WE/TensorRT-LLM/$f || { cp $P/$f $WE/TensorRT-LLM/$f && echo "restored pristine $f (new mtime)"; }
      for f in $EDITED; do cmp $P/$f $WE/TensorRT-LLM/$f && echo "pristine: $f"; done
      build pristine || exit 12
      echo "image md5: $(cat /lustre/fsw/coreai_comparch_inferencex/minma/sa_muse_trtllm/rebuild_fc6d/ref/img_libtensorrt_llm.md5 /lustre/fsw/coreai_comparch_inferencex/minma/sa_muse_trtllm/rebuild_fc6d/ref/img_libth_common.md5 | tr '\n' ' ')"
      cat $WE/out/pristine/MD5SUMS ;;
    patch)
      ( cd $WE/TensorRT-LLM && patch -p1 --forward --no-backup-if-mismatch < $KD/PATCH.diff ) || exit 13
      for f in $EDITED; do cmp -s $KD/src/b/$f $WE/TensorRT-LLM/$f && echo "patched == src/b: $f"; done
      build $TAG || exit 14
      cat $WE/out/$TAG/MD5SUMS ;;
  esac
done
echo "e1e2-build-done $(date -Is)"
