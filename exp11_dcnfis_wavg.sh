#!/usr/bin/env bash
# Experiment 11 rerun — DCNFIS with weighted-average rule aggregation.
#
# Reuses the Exp 11 soft 112-d Stage-1 checkpoint as-is (NOT retrained):
#   outputs/exp11/seq/seed_1_linear/stage1/best_model_1.pth
# Retrains only the DCNFIS Stage-2 heads (small k=1, large k=4; seeds 1-3)
# with --dcnfis_aggregation weighted_avg (see src/model.py DCNFISClassifier
# docstring for the aggregation itself). Exp 11 has no ANFIS heads, so this
# mirrors exp11.sh's DCNFIS training calls exactly, just with the new flag.
#
# Everything new lands under outputs/exp13 (heads + tti + plots) so the
# original Exp 11 linear/DCNFIS(logsumexp) runs under outputs/exp11 are left
# untouched:
#   outputs/exp13/seq/seed_<s>_dcnfis_r<k>_wavg/stage2_dcnfis_r<k>_wavg/best_model_<s>.pth
#   outputs/exp13/tti/<policy>/{small,large}_dcnfis_r{1,4}_wavg_seed<s>/tti_results.json
#   outputs/exp13/plots/...   (plot_tti_combined.py, Exp 11 baseline + Exp 13 wavg overlay)
#
# TTI uses src/tti.py (the class-level 112-concept protocol), matching
# tti_exp11.sh exactly (--concept_label_source class --class_level --mode
# random), not tti_cy_subset.py (that's the Exp 10 native-22 protocol).
#
# Prerequisite: bash exp11.sh already run (soft 112-d Stage-1 + eval concept
# cache; this script does not rebuild either).
#
# Override via env: SEEDS="1 2 3", RULES_SMALL=, RULES_LARGE=, LOG=, INPUT=,
#                   LABELS=, POLICIES="abstain zero oracle", N_TRIALS=,
#                   STAGE1=, TTI_DIR=, BASELINE_TTI_DIR=, PLOTS=, SKIP_PLOT=1.
set -euo pipefail

cd "$(dirname "$0")"   # repo root, so relative data/ paths resolve

SEEDS="${SEEDS:-1 2 3}"
RULES_SMALL="${RULES_SMALL:-1}"
RULES_LARGE="${RULES_LARGE:-4}"
LOG="${LOG:-outputs/exp13/seq}"
INPUT="${INPUT:-outputs/exp11/seq}"                          # where the Exp 11 soft Stage-1 lives
LABELS="${LABELS:-data/class_cert_112/class_cert_labels_112.pt}"
STAGE1="${STAGE1:-${INPUT}/seed_1_linear/stage1/best_model_1.pth}"
POLICIES="${POLICIES:-abstain zero oracle}"
SEEDS_TTI="${SEEDS}"
N_TRIALS="${N_TRIALS:-5}"
TTI_DIR="${TTI_DIR:-outputs/exp13/tti}"
BASELINE_TTI_DIR="${BASELINE_TTI_DIR:-outputs/exp11/tti}"    # Exp 11 linear/DCNFIS(logsumexp)
PLOTS="${PLOTS:-outputs/exp13/plots}"
SKIP_PLOT="${SKIP_PLOT:-0}"

SRC="class_cert_soft_112"    # same soft Stage-1 targets as exp11.sh

if [[ ! -f "$STAGE1" ]]; then
  echo "ERROR: soft 112-d Stage-1 checkpoint not found: $STAGE1" >&2
  echo "       Run exp11.sh first (it trains the 112-output soft Stage-1)." >&2
  exit 1
fi
if [[ ! -f "$LABELS" ]]; then
  echo "ERROR: $LABELS not found — run exp11.sh first." >&2
  exit 1
fi

# ── Retrain DCNFIS Stage-2 heads only, weighted-average aggregation ─────────
for SEED in $SEEDS; do
  for K in "$RULES_SMALL" "$RULES_LARGE"; do
    echo "================ Exp 11-wavg | seed=${SEED} | DCNFIS k=${K} (weighted_avg) ================"
    python src/train_sequential.py \
        --concept_label_source "$SRC" --class_cert_112_labels_path "$LABELS" \
        --classifier dcnfis --num_rules "$K" --dcnfis_aggregation weighted_avg \
        --seed "$SEED" --skip_stage1 --stage1_ckpt "$STAGE1" --log_dir "$LOG"
  done
done

# ── TTI sweep on the new heads only (mirrors tti_exp11.sh's run_tti) ────────
run_tti() {
  local prefix="$1"; shift
  local stage2="$1"; shift
  for POLICY in $POLICIES; do
    for SEED in $SEEDS_TTI; do
      local ckpt="${stage2//SEED/$SEED}"
      echo "=== ${prefix} | policy=${POLICY} | seed=${SEED} ==="
      python src/tti.py \
          --stage1_ckpts "$STAGE1" \
          --stage2_ckpts "$ckpt" \
          "$@" \
          --concept_label_source class \
          --class_level \
          --mode random --n_trials "$N_TRIALS" \
          --invisible_policy "$POLICY" \
          --out_dir "${TTI_DIR}/${POLICY}/${prefix}_seed${SEED}"
    done
  done
}

run_tti "small_dcnfis_r${RULES_SMALL}_wavg" \
    "${LOG}/seed_SEED_dcnfis_r${RULES_SMALL}_wavg/stage2_dcnfis_r${RULES_SMALL}_wavg/best_model_SEED.pth" \
    --classifier_kind dcnfis --num_rules "$RULES_SMALL" --dcnfis_aggregation weighted_avg

run_tti "large_dcnfis_r${RULES_LARGE}_wavg" \
    "${LOG}/seed_SEED_dcnfis_r${RULES_LARGE}_wavg/stage2_dcnfis_r${RULES_LARGE}_wavg/best_model_SEED.pth" \
    --classifier_kind dcnfis --num_rules "$RULES_LARGE" --dcnfis_aggregation weighted_avg

# ── Overlay plot: Exp 11 linear/DCNFIS(logsumexp) vs Exp 13 DCNFIS-WAvg ─────
if [ "$SKIP_PLOT" != "1" ]; then
  echo "================ Exp 11/13 | plot_tti_combined (with dcnfis_wavg overlay) ================"
  python src/plot_tti_combined.py \
      --tti_dir "$BASELINE_TTI_DIR" \
      --wavg_tti_dir "$TTI_DIR" \
      --out_dir "$PLOTS" \
      --policies $POLICIES
fi

echo "================ Exp 11-wavg done -> ${LOG} (heads), ${TTI_DIR} (tti), ${PLOTS} (plots) ================"
