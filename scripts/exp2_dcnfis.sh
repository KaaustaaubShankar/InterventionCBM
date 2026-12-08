#!/usr/bin/env bash
# Experiment 2 (DCNFIS only) — TRAIN small vs large DCNFIS Stage-2 heads.
#
# Mirrors the ANFIS exp2 training runs (small_anfis.sh / large_anfis.sh) but for
# the DCNFIS classifier:
#
#   small DCNFIS (k=1 rule)   --classifier dcnfis --num_rules 1
#   large DCNFIS (k=4 rules)  --classifier dcnfis --num_rules 4
#
# As in the rest of exp2, Stage-1 (X->C) is NOT retrained — every Stage-2 head
# reuses the seed-1 linear Stage-1 from exp1 (--skip_stage1). Only the Stage-2
# C->Y head varies, trained fresh per seed.
#
# Training only — evaluation (linear + ANFIS + DCNFIS together) is handled by
# evaluate_seeds.sh once these checkpoints exist.
#
# Outputs (namespaced under the shared exp2 dir, alongside the ANFIS/linear heads):
#   outputs/exp2/seed_${SEED}_dcnfis_r1/stage2_dcnfis_r1/best_model_${SEED}.pth
#   outputs/exp2/seed_${SEED}_dcnfis_r4/stage2_dcnfis_r4/best_model_${SEED}.pth
#
# Override defaults via env: SEEDS="1 2 3", SMALL_RULES=, LARGE_RULES=, STAGE1=.
set -euo pipefail

SEEDS="${SEEDS:-1 2 3}"
SMALL_RULES="${SMALL_RULES:-1}"
LARGE_RULES="${LARGE_RULES:-4}"
LOG="${LOG:-outputs/exp2}"
STAGE1="${STAGE1:-outputs/exp1/seed_1_linear/stage1/best_model_1.pth}"

if [[ ! -f "$STAGE1" ]]; then
  echo "ERROR: Stage-1 checkpoint not found: $STAGE1" >&2
  echo "       Run exp1 first (or set STAGE1=... to a valid checkpoint)." >&2
  exit 1
fi

echo "================ Exp 2 | DCNFIS only ================"
echo " seeds:       ${SEEDS}"
echo " small/large: r${SMALL_RULES} / r${LARGE_RULES}"
echo " stage1:      ${STAGE1} (reused, --skip_stage1)"
echo "===================================================="

# ── Train small + large DCNFIS Stage-2 heads per seed ───────────────────────
for SEED in $SEEDS; do
  for RULES in "$SMALL_RULES" "$LARGE_RULES"; do
    echo ">>> Training DCNFIS r${RULES} | seed ${SEED}"
    python src/train_sequential.py \
        --classifier dcnfis --num_rules "$RULES" --seed "$SEED" \
        --skip_stage1 --stage1_ckpt "$STAGE1" \
        --log_dir "$LOG"
    # → ${LOG}/seed_${SEED}_dcnfis_r${RULES}/stage2_dcnfis_r${RULES}/best_model_${SEED}.pth
  done
done

echo "================ Exp 2 DCNFIS training done ================"
echo "Run evaluate_seeds.sh to score linear + ANFIS + DCNFIS together."
