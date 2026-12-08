#!/usr/bin/env bash
# Group-level Test-Time Intervention sweep (Experiment 4).
#
# Runs each model config (small/large x linear/ANFIS/DCNFIS), 3 seeds, under each
# visibility policy:
#   abstain — paper method: only intervene on VISIBLE concepts, keep the model's
#             prediction for not-visible ones. (recommended / paper reproduction)
#   zero    — original repo code: force not-visible intervened concepts to 0.
#             (reproduces the earlier exp4 results, which used --use_invisible)
#   oracle  — ignore visibility entirely; intervene regardless. (optimistic bound)
#
# Outputs are namespaced by policy:
#   outputs/exp4/tti/<policy>/<config>_seed<seed>/
#
# Override the policies to run, e.g.:  POLICIES=abstain ./tti.sh
set -euo pipefail

STAGE1=outputs/exp1/seed_1_linear/stage1/best_model_1.pth
POLICIES="${POLICIES:-abstain zero oracle}"

# run_config <name> <stage2_path_template> <classifier flags...>
# "SEED" in the template is replaced with the seed number.
run_config() {
  local name="$1"; shift
  local stage2_tmpl="$1"; shift
  for POLICY in $POLICIES; do
    for SEED in 1 2 3; do
      local stage2="${stage2_tmpl//SEED/$SEED}"
      echo "=== ${name} | policy=${POLICY} | seed=${SEED} ==="
      python src/tti.py \
        --stage1_ckpts "$STAGE1" \
        --stage2_ckpts "$stage2" \
        "$@" \
        --mode random --n_trials 5 --invisible_policy "$POLICY" --class_level \
        --out_dir "outputs/exp4/tti/${POLICY}/${name}_seed${SEED}"
    done
  done
}

# ── Small linear ──────────────────────────────────────────────────────────
run_config small_linear \
  "outputs/exp2/seed_SEED_linear/stage2_linear/best_model_SEED.pth" \
  --classifier_kind linear

# ── Small ANFIS (k=1) ─────────────────────────────────────────────────────
run_config small_anfis_r1 \
  "outputs/exp2/seed_SEED_anfis_r1/stage2_anfis_r1/best_model_SEED.pth" \
  --classifier_kind anfis --num_rules 1

# ── Small DCNFIS (k=1) ────────────────────────────────────────────────────
run_config small_dcnfis_r1 \
  "outputs/exp2/seed_SEED_dcnfis_r1/stage2_dcnfis_r1/best_model_SEED.pth" \
  --classifier_kind dcnfis --num_rules 1

# ── Large linear (h=512) ──────────────────────────────────────────────────
run_config large_linear_h512 \
  "outputs/exp2/seed_SEED_linear_h512/stage2_linear_h512/best_model_SEED.pth" \
  --classifier_kind mlp --linear_hidden_dim 512

# ── Large ANFIS (k=4) ─────────────────────────────────────────────────────
run_config large_anfis_r4 \
  "outputs/exp2/seed_SEED_anfis_r4/stage2_anfis_r4/best_model_SEED.pth" \
  --classifier_kind anfis --num_rules 4

# ── Large DCNFIS (k=4) ────────────────────────────────────────────────────
run_config large_dcnfis_r4 \
  "outputs/exp2/seed_SEED_dcnfis_r4/stage2_dcnfis_r4/best_model_SEED.pth" \
  --classifier_kind dcnfis --num_rules 4