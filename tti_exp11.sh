#!/usr/bin/env bash
# Experiment 11 TTI — group Test-Time Intervention on the class-level 112-concept heads.
#
# Same 28-group reveal sweep as the standard tti.py protocol, applied to the
# Exp 11 heads (class-level binary 112-concept Stage-1, linear + DCNFIS only).
#
# GT intervention values come from the class-level binary labels (--class_level),
# so the oracle ceiling matches the Exp 11 Stage-2 training distribution.
#
# Output layout matches plot_tti.py / plot_tti_combined.py PAIRS:
#   outputs/exp11/tti/<policy>/small_linear_seed<s>/tti_results.json
#   outputs/exp11/tti/<policy>/small_dcnfis_r1_seed<s>/tti_results.json
#   outputs/exp11/tti/<policy>/large_linear_h512_seed<s>/tti_results.json
#   outputs/exp11/tti/<policy>/large_dcnfis_r4_seed<s>/tti_results.json
#
# Prerequisite: bash exp11.sh
#
# Override via env: POLICIES=, SEEDS=, RULES_SMALL=, RULES_LARGE=, HIDDEN=,
#                   N_TRIALS=, LOG=, STAGE1=, TTI_DIR=, PLOTS=, SKIP_PLOT=1.
set -euo pipefail

cd "$(dirname "$0")"

BASE="${BASE:-outputs/exp11}"
LOG="${LOG:-${BASE}/seq}"
STAGE1="${STAGE1:-${LOG}/seed_1_linear/stage1/best_model_1.pth}"
POLICIES="${POLICIES:-abstain zero oracle}"
SEEDS="${SEEDS:-1 2 3}"
RULES_SMALL="${RULES_SMALL:-1}"
RULES_LARGE="${RULES_LARGE:-4}"
HIDDEN="${HIDDEN:-512}"
N_TRIALS="${N_TRIALS:-5}"
TTI_DIR="${TTI_DIR:-${BASE}/tti}"
PLOTS="${PLOTS:-${BASE}/plots}"
SKIP_PLOT="${SKIP_PLOT:-0}"

SRC="class"

if [[ ! -f "$STAGE1" ]]; then
    echo "ERROR: Stage-1 checkpoint not found: $STAGE1" >&2
    echo "       Run exp11.sh first." >&2
    exit 1
fi

# run_tti <out_prefix> <stage2_ckpt> --classifier_kind <kind> [extra args...]
run_tti() {
    local prefix="$1"; shift
    local stage2="$1"; shift
    for POLICY in $POLICIES; do
        for SEED in $SEEDS; do
            local ckpt="${stage2//SEED/$SEED}"
            echo "=== ${prefix} | policy=${POLICY} | seed=${SEED} ==="
            python src/tti.py \
                --stage1_ckpts "$STAGE1" \
                --stage2_ckpts "$ckpt" \
                "$@" \
                --concept_label_source "$SRC" \
                --class_level \
                --mode random --n_trials "$N_TRIALS" \
                --invisible_policy "$POLICY" \
                --out_dir "${TTI_DIR}/${POLICY}/${prefix}_seed${SEED}"
        done
    done
}

# ── small heads ───────────────────────────────────────────────────────────────
run_tti "small_linear" \
    "${LOG}/seed_SEED_linear/stage2_linear/best_model_SEED.pth" \
    --classifier_kind linear

run_tti "small_dcnfis_r${RULES_SMALL}" \
    "${LOG}/seed_SEED_dcnfis_r${RULES_SMALL}/stage2_dcnfis_r${RULES_SMALL}/best_model_SEED.pth" \
    --classifier_kind dcnfis --num_rules "$RULES_SMALL"

# ── large heads ───────────────────────────────────────────────────────────────
run_tti "large_linear_h${HIDDEN}" \
    "${LOG}/seed_SEED_linear_h${HIDDEN}/stage2_linear_h${HIDDEN}/best_model_SEED.pth" \
    --classifier_kind linear --linear_hidden_dim "$HIDDEN"

run_tti "large_dcnfis_r${RULES_LARGE}" \
    "${LOG}/seed_SEED_dcnfis_r${RULES_LARGE}/stage2_dcnfis_r${RULES_LARGE}/best_model_SEED.pth" \
    --classifier_kind dcnfis --num_rules "$RULES_LARGE"

# ── plots ─────────────────────────────────────────────────────────────────────
if [ "$SKIP_PLOT" != "1" ]; then
    echo "================ Exp 11 TTI | plot ================"
    python src/plot_tti_combined.py \
        --tti_dir "$TTI_DIR" \
        --out_dir "$PLOTS" \
        --policies $POLICIES
fi

echo "================ Exp 11 TTI done -> ${TTI_DIR} ================"
