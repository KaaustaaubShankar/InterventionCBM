#!/usr/bin/env bash
# Experiment 8 — Test-Time Intervention sweep for the C→Y heads.
#
# A proper predicted->GT TTI: by DEFAULT the n_replace=0 starting concepts are the
# real per-image predictions of a Stage-1 ConceptPredictor (Exp 1's backbone),
# sliced to the head's 22-concept subset; each step then REVEALS the GT value of
# more attribute groups, climbing to the full-subset ceiling.
#
#   n_replace = 0          every concept = Stage-1 prediction  (predicted acc)
#   n_replace = n_groups   every concept = GT                  (= Exp 8 test acc)
#
# Set STAGE1="" to skip Stage-1 and start from a constant baseline instead.
#
# Assumes the heads have already been trained (bash exp8.sh) so the run folders
# outputs/experiment_8/seed_<seed>_<tag>/ exist with result.json + checkpoint.
#
# Outputs:
#   outputs/experiment_8/tti/<tag>/{results.txt,tti_results.json,tti_curve.png}
#
# Override via env: NUM_RULES=, HEADS=, SEEDS="1 2 3", STAGE1=<ckpt|"">,
#                   BASELINE=mean|zero (only when STAGE1="").
set -euo pipefail

cd "$(dirname "$0")"   # repo root, so relative data/ paths resolve

NUM_RULES="${NUM_RULES:-4}"
HEADS="${HEADS:-linear anfis dcnfis}"
SEEDS="${SEEDS:-1}"          # space-separated list of seeds to average over
STAGE1="${STAGE1:-outputs/exp1/seed_1_linear/stage1/best_model_1.pth}"
BASELINE="${BASELINE:-mean}"

tag_for() {  # echo the run tag for a head
  case "$1" in
    linear) echo "linear_h512" ;;   # Exp 8 default linear is the h=512 MLP
    *)      echo "$1_r${NUM_RULES}" ;;
  esac
}

for HEAD in $HEADS; do
  TAG="$(tag_for "$HEAD")"
  RUN_DIRS=()
  for SEED in $SEEDS; do
    RUN_DIRS+=("outputs/experiment_8/seed_${SEED}_${TAG}")
  done
  echo "================ Exp 8 TTI | head=${HEAD} | tag=${TAG} | seeds=${SEEDS} ================"
  if [ -n "$STAGE1" ]; then
    python src/tti_cy_subset.py \
        --run_dirs "${RUN_DIRS[@]}" \
        --stage1_ckpt "$STAGE1" \
        --out_dir "outputs/experiment_8/tti/${TAG}"
  else
    python src/tti_cy_subset.py \
        --run_dirs "${RUN_DIRS[@]}" \
        --no_stage1 --baseline "$BASELINE" \
        --out_dir "outputs/experiment_8/tti/${TAG}"
  fi
done
