#!/usr/bin/env bash
# Experiment 9 (DCNFIS only) — one-time TRAIN of small + large DCNFIS Stage-2 heads
# on the 22-concept bottleneck.
#
# Mirrors exp2_dcnfis.sh, but for Exp 9: the Stage-2 head is restricted to the 22
# interpretable concepts (--concept_indices) and reuses the Exp 9 **22-output**
# Stage-1 (the retrained dagger backbone from exp9.sh's 9.1 step), NOT exp1's
# 112-output backbone:
#
#   small DCNFIS (k=1 rule)   --classifier dcnfis --num_rules 1
#   large DCNFIS (k=4 rules)  --classifier dcnfis --num_rules 4
#
# Stage-1 is NOT retrained — every head reuses the shared 22-output Stage-1 via
# --skip_stage1. Use this if you trained the linear/ANFIS heads (exp9.sh) but want
# to add DCNFIS afterwards; exp9.sh already trains these, so running both is fine
# (it just retrains the same heads).
#
# Outputs (alongside the other Exp 9 heads):
#   outputs/exp9/seed_${SEED}_dcnfis_r1/stage2_dcnfis_r1/best_model_${SEED}.pth
#   outputs/exp9/seed_${SEED}_dcnfis_r4/stage2_dcnfis_r4/best_model_${SEED}.pth
#   (each with result.json so tti_exp9.sh / plot_tti can pick them up)
#
# Override defaults via env: SEEDS="1 2 3", SMALL_RULES=, LARGE_RULES=, LOG=,
#                            STAGE1=, SUBSET=.
set -euo pipefail

cd "$(dirname "$0")"   # repo root, so relative data/ paths resolve

SEEDS="${SEEDS:-1 2 3}"
SMALL_RULES="${SMALL_RULES:-1}"
LARGE_RULES="${LARGE_RULES:-4}"
LOG="${LOG:-outputs/exp9}"
STAGE1="${STAGE1:-${LOG}/seed_1_linear/stage1/best_model_1.pth}"   # 22-output backbone from exp9.sh
SUBSET="${SUBSET:-0,1,2,3,37,38,39,40,41,42,43,44,51,52,76,77,86,87,88,99,100,101}"

if [[ ! -f "$STAGE1" ]]; then
  echo "ERROR: Exp 9 Stage-1 checkpoint not found: $STAGE1" >&2
  echo "       Run exp9.sh first (its 9.1 step trains the 22-output Stage-1)," >&2
  echo "       or set STAGE1=... to a valid 22-output ConceptPredictor checkpoint." >&2
  exit 1
fi

echo "================ Exp 9 | DCNFIS only ================"
echo " seeds:        ${SEEDS}"
echo " small/large:  r${SMALL_RULES} / r${LARGE_RULES}"
echo " stage1:       ${STAGE1} (22-output, reused via --skip_stage1)"
echo " concepts:     22-col subset (--concept_indices)"
echo "===================================================="

# ── Train small + large DCNFIS Stage-2 heads per seed (on the 22-d predicted concepts) ──
for SEED in $SEEDS; do
  for RULES in "$SMALL_RULES" "$LARGE_RULES"; do
    echo ">>> Training DCNFIS r${RULES} | seed ${SEED}"
    python src/train_sequential.py \
        --classifier dcnfis --num_rules "$RULES" --seed "$SEED" \
        --skip_stage1 --stage1_ckpt "$STAGE1" \
        --concept_indices "$SUBSET" \
        --log_dir "$LOG"
    # → ${LOG}/seed_${SEED}_dcnfis_r${RULES}/stage2_dcnfis_r${RULES}/best_model_${SEED}.pth
  done
done

echo "================ Exp 9 DCNFIS training done -> ${LOG} ================"
echo "Run tti_exp9.sh to add DCNFIS to the TTI curves / plot_tti overlays."
