#!/usr/bin/env bash
# Experiment 10.4 — group Test-Time Intervention on the UNCERTAINTY-trained heads.
#
# The headline. Same 7-group reveal sweep as Exp 9.4 (src/tti_cy_subset.py), but
# the heads under test are the Exp 10.2 heads trained on SOFT certainty Stage-1
# targets, and the n=0 vector comes from the soft 22-output Stage-1. On reveal the
# group is set to its HARD GT binary (one concept -> 1, rest -> 0) — the standard
# human correction, NOT the soft value. tti_cy_subset.py pulls the reveal value
# from load_class_concept_split(test.pkl, SUBSET_112) = exactly class_cert_hard.
#
# No --concept_indices: the Exp 10 heads record concept_indices = SUBSET_112 in
# their result.json, and tti_cy_subset auto-detects the native-22 Stage-1.
#
# Runs one TTI per (policy, seed) into plot_tti's policy-namespaced layout:
#   outputs/exp10/tti/<policy>/<run_prefix>_seed<seed>/tti_results.json
# with run_prefix matching plot_tti.py's PAIRS:
#   small:  small_linear        small_anfis_r1   small_dcnfis_r1
#   large:  large_linear_h512   large_anfis_r4   large_dcnfis_r4
#
# Then plot_tti overlays + tti_slope.py compares each head's slope vs linear and
# vs its Exp 9.4 (hard-trained) counterpart under oracle (the success criterion).
#
# Prerequisite: bash exp10_seq.sh  (trains soft Stage-1 + all six heads, seeds 1-3).
# (Optional) bash exp9.sh / tti_exp9.sh for the hard-trained Exp 9.4 slope baseline.
#
# Override via env: POLICIES="abstain zero oracle", SEEDS="1 2 3", RULES_SMALL=,
#                   RULES_LARGE=, HIDDEN=, N_TRIALS=, LOG=, STAGE1=, BASE=,
#                   EXP9_TTI=, SKIP_PLOT=1, SKIP_SLOPE=1.
set -euo pipefail

cd "$(dirname "$0")"   # repo root, so relative data/ paths resolve

BASE="${BASE:-outputs/exp10}"
LOG="${LOG:-${BASE}/seq}"                                   # where the Exp 10.2 heads live
STAGE1="${STAGE1:-${LOG}/seed_1_linear/stage1/best_model_1.pth}"   # soft 22-output Stage-1
POLICIES="${POLICIES:-abstain zero oracle}"
SEEDS="${SEEDS:-1 2 3}"
RULES_SMALL="${RULES_SMALL:-1}"
RULES_LARGE="${RULES_LARGE:-4}"
HIDDEN="${HIDDEN:-512}"
N_TRIALS="${N_TRIALS:-5}"
TTI_DIR="${TTI_DIR:-${BASE}/tti}"
PLOTS="${PLOTS:-${BASE}/plots}"
EXP9_TTI="${EXP9_TTI:-outputs/exp9/tti}"                    # hard-trained baseline (10.4 comparison)
SKIP_PLOT="${SKIP_PLOT:-0}"
SKIP_SLOPE="${SKIP_SLOPE:-0}"

if [[ ! -f "$STAGE1" ]]; then
  echo "ERROR: soft Stage-1 checkpoint not found: $STAGE1" >&2
  echo "       Run exp10_seq.sh first (it trains the 22-output soft Stage-1)." >&2
  exit 1
fi

# run_config <plot_tti_run_prefix> <stage2_subdir_template>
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
  echo "================ Exp 10.4 | plot_tti ================"
  python src/plot_tti.py --tti_dir "$TTI_DIR" --out_dir "$PLOTS"
fi

# ── slope table: Exp 10 (uncertainty-trained) vs Exp 9.4 (hard-trained) ───────
if [ "$SKIP_SLOPE" != "1" ]; then
  echo "================ Exp 10.4 | tti_slope (vs Exp 9.4) ================"
  SLOPE_ARGS=(--exp10_tti "$TTI_DIR" --out "${PLOTS}/slope_table.json")
  if [ -d "$EXP9_TTI" ]; then
    SLOPE_ARGS+=(--exp9_tti "$EXP9_TTI")
  else
    echo "Note: ${EXP9_TTI} not found — reporting Exp 10 slopes only (run tti_exp9.sh for the baseline)."
  fi
  python src/tti_slope.py "${SLOPE_ARGS[@]}"
fi

echo "================ Exp 10.4 done -> ${TTI_DIR}  (plots + slope table in ${PLOTS}) ================"
