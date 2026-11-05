#!/bin/bash
# Copy the cpp_rebuild tree (source + 7.4 GB cpp/build, mtimes preserved) into the E1/E2 work dir.
# Source = the shared cpp_rebuild copy (rebuild_fc6d/TensorRT-LLM, itself a copy of xiaow's fc6d7acc84 tree, which has
# since been archived). Read-only on the source side. The shared copy carries the patch_v3 fmhaKernels.h; build.sbatch
# restores the pristine file in OUR copy before the first make.
set -uo pipefail
S=/lustre/fsw/coreai_comparch_inferencex/minma/sa_muse_trtllm/rebuild_fc6d/TensorRT-LLM
DST=/lustre/fsw/coreai_comparch_inferencex/minma/sa_muse_trtllm/rebuild_fc6d_e1e2/TensorRT-LLM
mkdir -p $DST
cd $S || exit 1
t0=$(date +%s)
{
  for e in $(ls -A); do case $e in build|cpp) ;; *) printf '%s\0' "./$e";; esac; done
  for e in $(ls -A cpp); do case $e in build) ;; *) printf '%s\0' "./cpp/$e";; esac; done
  for e in $(ls -A cpp/build); do case $e in tensorrt_llm) ;; *) printf '%s\0' "./cpp/build/$e";; esac; done
  for e in $(ls -A cpp/build/tensorrt_llm); do printf '%s\0' "./cpp/build/tensorrt_llm/$e"; done
} | xargs -0 -P 32 -I{} rsync -aR {} $DST/
echo "parallel pass rc=$? $(( $(date +%s) - t0 )) s"
rsync -a --exclude=/build/ ./ $DST/
echo "final pass rc=$? $(( $(date +%s) - t0 )) s"
test -f $DST/.MINMA_REBUILD_COPY_MARKER && echo "marker present"
echo COPY-DONE
