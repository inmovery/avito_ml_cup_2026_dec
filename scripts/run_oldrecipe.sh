#!/usr/bin/env bash
# Train one seed of T-C v2 or T-B v2 with the old winning recipe on ONE GPU, then write the checkpoint and
# the val / test predictions (float32 .npy, flat row order: 1,389,971 val rows, 2,904,806 test rows).
#
# Usage (from anywhere; the script cds to the repo root):
#   GPU=3 MEMMAP=data/memmap OUT=data/oldrecipe \
#   PRANDOM=/root/w/repo/artifacts/exploration/train_prandom.npz \
#   TEACHER=/root/w/repo/artifacts/teachers/teacher_mean11.npy \
#   EXTRAS="configs/oldrecipe/extras_old_full.toml" \
#   EXTRA_DIRS="old=/root/w/repo/artifacts/feature_cache" \
#   scripts/run_oldrecipe.sh tC 951 [any extra CLI flags, e.g. --dry-run-steps 300]
#
# Environment:
#   GPU         physical GPU index (CUDA_VISIBLE_DEVICES), default 0
#   MEMMAP      v2 memmap root with train/ val/ test/ val_meta.npz, default data/memmap
#   OUT         output root (checkpoints/ logs/ predictions/ reports/), default data/oldrecipe
#   PRANDOM     per-train-feed random-order probability (.npz with fidx/p_random, or per-feed .npy) [required]
#   TEACHER     per-train-row teacher scores .npy, or "none" for clicks only [required, to be explicit]
#   RECIPE      default configs/oldrecipe/<family>_v2_oldrecipe.toml
#   EXTRAS      space-separated extras TOMLs (optional)
#   EXTRA_DIRS  space-separated KEY=PATH roots overriding [extra_dirs] of the TOMLs (optional)
#   TAG         optional name tag (e.g. t11, t25, nokd)
#   PY          python executable, default python
set -euo pipefail

FAMILY="${1:?family: tC or tB}"
SEED="${2:-951}"
shift 2 || shift $#

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

case "$FAMILY" in
  tC) MODULE="src.tC_hstu_ranker.train_oldrecipe" ;;
  tB) MODULE="src.tB_e2e_trans.train_oldrecipe" ;;
  *) echo "family must be tC or tB, got '$FAMILY'" >&2; exit 2 ;;
esac

GPU="${GPU:-0}"
MEMMAP="${MEMMAP:-data/memmap}"
OUT="${OUT:-data/oldrecipe}"
RECIPE="${RECIPE:-configs/oldrecipe/${FAMILY}_v2_oldrecipe.toml}"
PRANDOM="${PRANDOM:?set PRANDOM to the train_prandom .npz/.npy}"
TEACHER="${TEACHER:?set TEACHER to the teacher .npy or to none}"
PY="${PY:-python}"
TAG="${TAG:-}"

ARGS=(--recipe "$RECIPE" --memmap-dir "$MEMMAP" --out-dir "$OUT" --seed "$SEED"
      --prandom "$PRANDOM" --teacher "$TEACHER" --device cuda:0)
[[ -n "$TAG" ]] && ARGS+=(--tag "$TAG")
for f in ${EXTRAS:-}; do ARGS+=(--extras "$f"); done
for kv in ${EXTRA_DIRS:-}; do ARGS+=(--extra-dir "$kv"); done

mkdir -p "$OUT/logs"
STDOUT_LOG="$OUT/logs/stdout_${FAMILY}${TAG:+_$TAG}_s${SEED}.log"
echo "[run_oldrecipe] $(date -u +%FT%TZ) GPU=$GPU $PY -m $MODULE ${ARGS[*]} $*" | tee -a "$STDOUT_LOG"

export CUDA_VISIBLE_DEVICES="$GPU"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export NUMPY_MADVISE_HUGEPAGE=0
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

"$PY" -m "$MODULE" "${ARGS[@]}" "$@" 2>&1 | tee -a "$STDOUT_LOG"
exit "${PIPESTATUS[0]}"
