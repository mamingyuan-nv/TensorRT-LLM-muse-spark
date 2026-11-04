#!/bin/bash
# submit_tbcg0.sh [<lab rev>] : submits T-BCG-0 (run_tbcg0.sbatch) for one lab commit against one stage tag.
#   <lab rev>  a commit of the lab worktree (default HEAD of $LABTREE, default _an/dep8_v2/tree_lab)
#   STAGE      the stage tag whose package and engine files are tested (default v2s0)
# Makes two read-only inputs under out/lab/tbcg0/ (each built aside and renamed into place; an existing one is reused only
# when identical to a fresh export, never rewritten) and submits the sbatch from the lab export (committed bytes only):
#   snap_<lab sha12>/            git archive of <lab rev>: tests/ (the harness + this launcher)
#   v2tree_<stage>_<sha12>/      tools/tree_check.sh <STAGE> export: the modeling_v2 package + declared engine files
# Refuses when <lab rev> changes anything but tests/ relative to the stage tag (the lab branch adds tests only, so the
# package under test is exactly the tag's), when <lab rev> is HEAD and the worktree is dirty, and when the submitting
# shell exports MUSESPARK_*/TRTLLM_*/TLLM_*/TRT_LLM_*/PYTHONPATH/PYTHONHOME/PYTHONSTARTUP/LD_PRELOAD (sbatch/srun
# would carry them into every rank; same rule as tools/submit_arm.sh). DRY_RUN=1 does everything but sbatch.
set -euo pipefail
R=/lustre/fsw/coreai_comparch_inferencex/minma/sa_muse_trtllm/si_static_1027
V=$R/_an/dep8_v2; LT=${LABTREE:-$V/tree_lab}; STAGE=${STAGE:-v2s0}
leak=$(env | grep -E '^(MUSESPARK_|TRTLLM_|TLLM_|TRT_LLM_|PYTHONPATH=|PYTHONHOME=|PYTHONSTARTUP=|LD_PRELOAD=)' | cut -d= -f1 \
  | tr '\n' ' ' || true)
[ -z "$leak" ] || { echo "submit_tbcg0: refusing, the submitting shell exports: $leak" >&2; exit 1; }
rev=${1:-HEAD}
sha=$(git -C $LT rev-parse --verify "$rev^{commit}"); s12=${sha:0:12}
stsha=$(git -C $LT rev-parse --verify "$STAGE^{commit}")
if [ "$rev" = HEAD ] && [ -n "$(git -C $LT status --porcelain)" ]; then
  echo "submit_tbcg0: refusing, $LT has uncommitted changes" >&2; exit 1
fi
bad=$(git -C $LT diff --name-only $stsha $sha | grep -v '^tests/' || true)
[ -z "$bad" ] || { echo "submit_tbcg0: refusing, $rev changes non-test paths vs $STAGE: $bad" >&2; exit 1; }
B=$V/out/lab/tbcg0; mkdir -p $B
# Both inputs are built in a private temporary directory and renamed into place in one step, and an existing one is never
# rewritten: a queued or running job mounts them (tree_check.sh <tag> <dest> alone deletes and re-copies <dest> in place,
# which raced a resubmission against a running job's read-only package mount). An existing input is reused only when a
# fresh export is byte-identical to it; otherwise the submission is refused.
TMP=$(mktemp -d $B/.submit_tbcg0.XXXXXX)
trap 'chmod -R u+w $TMP 2>/dev/null; rm -rf $TMP' EXIT
place() {  # place <fresh dir> <final dir>: rename into place, or reuse an identical existing one
  if mv -T "$1" "$2" 2>/dev/null; then echo "submit_tbcg0: created $2"; return 0; fi
  if diff -r "$1" "$2" > /dev/null; then echo "submit_tbcg0: reusing $2 (identical to a fresh export)"; return 0; fi
  echo "submit_tbcg0: refusing, $2 exists and differs from a fresh export (in use by an earlier job?)" >&2; exit 1
}
SNAP=$B/snap_$s12
mkdir -p $TMP/snap
git -C $LT archive $sha tests | tar -x -C $TMP/snap
echo "$sha $rev" > $TMP/snap/LAB_COMMIT
chmod -R a-w $TMP/snap/tests $TMP/snap/LAB_COMMIT
place $TMP/snap $SNAP
V2T=$B/v2tree_${STAGE}_${stsha:0:12}
$R/tools/tree_check.sh $STAGE $TMP/v2t
place $TMP/v2t $V2T
[ "$(cut -d' ' -f1 $V2T/TREE_COMMIT)" = "$stsha" ] || { echo "submit_tbcg0: TREE_COMMIT mismatch" >&2; exit 1; }
if find $SNAP $V2T \( -name __pycache__ -o -name '*.pyc' \) | grep -q .; then
  echo "submit_tbcg0: bytecode in the exports" >&2; exit 1
fi
SB=$SNAP/tests/unittest/_torch/modeling_v2/models/musespark_open/muse_spark_open_816b_a42b_nvfp4__sm_107__dep8/lab/run_tbcg0.sbatch
echo "submit_tbcg0: lab $sha, stage $STAGE $stsha, snapshot $SNAP, export $V2T"
[ "${DRY_RUN:-0}" = 1 ] && { echo "submit_tbcg0: DRY_RUN, not submitted"; exit 0; }
sbatch --export=ALL,LAB=$SNAP,V2T=$V2T,LABSHA=$sha,STAGE=$STAGE ${SBATCH_ARGS:-} $SB
