#!/usr/bin/env bash
# Experiment 10.2/10.4 rerun — DCNFIS with weighted-average rule aggregation.
#
# Reuses the Exp 10.2 soft Stage-1 checkpoint as-is (NOT retrained). Retrains
# only the DCNFIS Stage-2 heads (small k=1, large k=4; seeds 1-3) with the new
# `--dcnfis_aggregation weighted_avg` option added to DCNFISClassifier:
#
#   weights_r = softmax_r(omega_{c,r})     # normalized firing strength
#   z_c       = sum_r weights_r * zeta_{c,r}
#
# instead of the original z_c = logsumexp_r(zeta_{c,r}). See src/model.py
# DCNFISClassifier docstring for the full derivation.
#
# The linear/ANFIS heads and the original logsumexp-DCNFIS heads trained by
# exp10_seq.sh are left untouched — the new heads land in sibling directories
# (classifier_tag appends "_wavg" automatically) so nothing collides:
#
#   outputs/exp10/seq/seed_<s>_dcnfis_r<k>_wavg/stage2_dcnfis_r<k>_wavg/best_model_<s>.pth
#
# Then runs the same group TTI sweep as tti_exp10.sh (src/tti_cy_subset.py),
# but only for the two new wavg heads, into:
#
#   outputs/exp10/tti/<policy>/{small,large}_dcnfis_r{1,4}_wavg_seed<seed>/tti_results.json
#
# NOTE: plot_tti.py / tti_slope.py have hardcoded run-name prefixes (PAIRS in
# plot_tti.py) and do not yet know about the "_wavg" runs, so this script does
# NOT call them. Compare tti_results.json across
#   outputs/exp10/tti/<policy>/{small,large}_dcnfis_r{1,4}_seed<seed>          (logsumexp)
#   outputs/exp10/tti/<policy>/{small,large}_dcnfis_r{1,4}_wavg_seed<seed>     (weighted_avg)
# directly, or extend plot_tti.py's PAIRS if you want an overlay plot.
#
# Prerequisite: bash exp10_seq.sh already run (uses its soft Stage-1 + eval
# concept dataset cache; this script does not rebuild either).
#
# Override via env: SEEDS="1 2 3", RULES_SMALL=, RULES_LARGE=, LOG=, LABELS=,
#                   POLICIES="abstain zero oracle", N_TRIALS=, STAGE1=, TTI_DIR=.
set -euo pipefail

cd "$(dirname "$0")"   # repo root, so relative data/ paths resolve

SEEDS="${SEEDS:-1 2 3}"
RULES_SMALL="${RULES_SMALL:-1}"
RULES_LARGE="${RULES_LARGE:-4}"
LOG="${LOG:-outputs/exp12/seq}"
INPUT="${INPUT:-outputs/exp10/seq}"
LABELS="${LABELS:-data/class_cert/class_cert_labels.pt}"
STAGE1="${STAGE1:-${INPUT}/seed_1_linear/stage1/best_model_1.pth}"
POLICIES="${POLICIES:-abstain zero oracle}"
N_TRIALS="${N_TRIALS:-5}"
TTI_DIR="${TTI_DIR:-outputs/exp12/tti}"

SRC="class_cert_soft"    # same soft Stage-1 targets as exp10_seq.sh

if [[ ! -f "$STAGE1" ]]; then
  echo "ERROR: soft Stage-1 checkpoint not found: $STAGE1" >&2
  echo "       Run exp10_seq.sh first (it trains the 22-output soft Stage-1)." >&2
  exit 1
fi
if [[ ! -f "$LABELS" ]]; then
  echo "ERROR: $LABELS not found — run exp10_seq.sh first." >&2
  exit 1
fi

# ── Retrain DCNFIS Stage-2 heads only, weighted-average aggregation ─────────
for SEED in $SEEDS; do
  for K in "$RULES_SMALL" "$RULES_LARGE"; do
    echo "================ Exp 10.2-wavg | seed=${SEED} | DCNFIS k=${K} (weighted_avg) ================"
    python src/train_sequential.py \
        --concept_label_source "$SRC" --class_cert_labels_path "$LABELS" \
        --classifier dcnfis --num_rules "$K" --dcnfis_aggregation weighted_avg \
        --seed "$SEED" --skip_stage1 --stage1_ckpt "$STAGE1" --log_dir "$LOG"
  done
done

# ── TTI sweep on the new heads only (mirrors tti_exp10.sh's run_config) ─────
run_config() {
  local prefix="$1"; shift
  local stage2_tmpl="$1"; shift
  for POLICY in $POLICIES; do
    for SEED in $SEEDS; do
      local run_dir="${LOG}/${stage2_tmpl//SEED/$SEED}"
      echo "=== ${prefix} | policy=${POLICY} | seed=${SEED} ==="
      python src/tti_cy_subset.py \
        --run_dirs "$run_dir" \
        --stage1_ckpt "$STAGE1" \
        --n_trials "$N_TRIALS" \
        --invisible_policy "$POLICY" \
        --out_dir "${TTI_DIR}/${POLICY}/${prefix}_seed${SEED}"
    done
  done
}

run_config "small_dcnfis_r${RULES_SMALL}_wavg" "seed_SEED_dcnfis_r${RULES_SMALL}_wavg/stage2_dcnfis_r${RULES_SMALL}_wavg"
run_config "large_dcnfis_r${RULES_LARGE}_wavg" "seed_SEED_dcnfis_r${RULES_LARGE}_wavg/stage2_dcnfis_r${RULES_LARGE}_wavg"

echo "================ Exp 10.2/10.4-wavg done -> ${LOG} (heads), ${TTI_DIR} (tti) ================"
