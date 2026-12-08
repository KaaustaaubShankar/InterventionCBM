#!/usr/bin/env bash
# Experiment 9.4 — group Test-Time Intervention on the 22-concept bottleneck,
# laid out so src/plot_tti.py can overlay the comparable heads.
#
# Runs the predicted->GT group reveal (src/tti_cy_subset.py) for every comparable
# head, ONE run per (policy, seed), into plot_tti's policy-namespaced layout:
#
#   outputs/exp9/tti/<policy>/<run_prefix>_seed<seed>/tti_results.json
#
# with run_prefix EXACTLY matching plot_tti.py's PAIRS so its small/large panels
# overlay linear vs ANFIS vs DCNFIS at matched scale & seed:
#
#   small:  small_linear        small_anfis_r1   small_dcnfis_r1
#   large:  large_linear_h512   large_anfis_r4   large_dcnfis_r4
#
# n_replace = 0 is the genuine predicted-concept accuracy; n_replace = 7 reveals
# all 7 groups (the 22-concept GT ceiling). The sweep starts from the Exp 9
# 22-output Stage-1's predictions (auto-detected: no 112->subset slicing).
#
# Policies (per-image annotator certainty over the 22 concepts, read from each
# record's 312-long attribute_certainty and sliced via selected_attr_ids.json):
#   abstain — never reveal not-visible (certainty==1) concepts (paper method)
#   zero    — reveal not-visible concepts as 0 (repo behavior)
#   oracle  — ignore visibility, reveal GT (optimistic bound)
# With >=2 policies present, plot_tti also draws policy_comparison.png.
#
# Prerequisite: bash exp9.sh  (trains the Stage-1 + all six heads, seeds 1-3).
#
# Outputs:
#   outputs/exp9/tti/<policy>/<run_prefix>_seed<seed>/{results.txt,tti_results.json,tti_curve.png}
#   outputs/exp9/plots/<policy>/seed<seed>_comparison.png  (small & large: linear/ANFIS/DCNFIS)
#   outputs/exp9/plots/<policy>/summary_comparison.png      (mean +/- std across seeds)
#   outputs/exp9/plots/policy_comparison.png                (one line per policy)
#
# Override via env: POLICIES="abstain zero oracle", SEEDS="1 2 3", RULES_SMALL=,
#                   RULES_LARGE=, HIDDEN=, N_TRIALS=, LOG=, STAGE1=, TTI_DIR=, SKIP_PLOT=1.
# NOTE: plot_tti.py hardcodes the r1/r4/h512 run prefixes — keep these defaults
# if you want the plotting step to find the runs.
set -euo pipefail

cd "$(dirname "$0")"   # repo root, so relative data/ paths resolve

LOG="${LOG:-outputs/exp9}"
STAGE1="${STAGE1:-${LOG}/seed_1_linear/stage1/best_model_1.pth}"
POLICIES="${POLICIES:-abstain zero oracle}"
SEEDS="${SEEDS:-1 2 3}"
RULES_SMALL="${RULES_SMALL:-1}"
RULES_LARGE="${RULES_LARGE:-4}"
HIDDEN="${HIDDEN:-512}"
N_TRIALS="${N_TRIALS:-5}"
TTI_DIR="${TTI_DIR:-${LOG}/tti}"
SKIP_PLOT="${SKIP_PLOT:-0}"

# run_config <plot_tti_run_prefix> <stage2_subdir_template>
# "SEED" in the template is replaced per seed; one TTI run per (policy, seed)
# (plot_tti averages across the per-seed files itself).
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

# ── small heads (linear / ANFIS k=1 / DCNFIS k=1) ────────────────────────────
run_config "small_linear"                 "seed_SEED_linear/stage2_linear"
run_config "small_anfis_r${RULES_SMALL}"  "seed_SEED_anfis_r${RULES_SMALL}/stage2_anfis_r${RULES_SMALL}"
run_config "small_dcnfis_r${RULES_SMALL}" "seed_SEED_dcnfis_r${RULES_SMALL}/stage2_dcnfis_r${RULES_SMALL}"

# ── large heads (linear h=512 / ANFIS k=4 / DCNFIS k=4) ──────────────────────
run_config "large_linear_h${HIDDEN}"      "seed_SEED_linear_h${HIDDEN}/stage2_linear_h${HIDDEN}"
run_config "large_anfis_r${RULES_LARGE}"  "seed_SEED_anfis_r${RULES_LARGE}/stage2_anfis_r${RULES_LARGE}"
run_config "large_dcnfis_r${RULES_LARGE}" "seed_SEED_dcnfis_r${RULES_LARGE}/stage2_dcnfis_r${RULES_LARGE}"

# ── overlay plot (small & large: linear vs ANFIS vs DCNFIS) ───────────────────
if [ "$SKIP_PLOT" != "1" ]; then
  echo "================ Exp 9.4 | plot_tti ================"
  python src/plot_tti.py --tti_dir "$TTI_DIR" --out_dir "${LOG}/plots"
fi

echo "================ Exp 9.4 done -> ${TTI_DIR}  (plots in ${LOG}/plots) ================"
