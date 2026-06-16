#!/usr/bin/env bash
# Experiment 5 — add the LARGE linear head only (112 -> 512 -> 200 MLP).
#
# Reuses the EXISTING instance-level Stage-1 models and the EXISTING ANFIS heads
# trained by exp5.sh — nothing upstream is retrained. This script only:
#   1. trains the large linear Stage-2 head on each regime's existing Stage-1,
#   2. re-runs eval comparing that large linear vs the (unchanged) ANFIS.
#
# Prerequisite: exp5.sh must have already produced, per regime:
#   outputs/exp5/<regime>/seed_1_linear/stage1/best_model_1.pth      (Stage-1)
#   outputs/exp5/<regime>/seed_1_anfis_r4/stage2_anfis_r4/best_model_1.pth (ANFIS)
#
# New outputs (do NOT clobber the small-linear eval):
#   outputs/exp5/<regime>/seed_1_linear_h512/stage2_linear_h512/best_model_1.pth
#   outputs/exp5/<regime>/eval_h512/sequential_eval.json
set -euo pipefail

SEED=1
NUM_RULES=4
HIDDEN=512
REGIMES="${REGIMES:-hard soft}"

for REGIME in $REGIMES; do
  SRC="instance_${REGIME}"
  LOG="outputs/exp5/${REGIME}"
  STAGE1="${LOG}/seed_${SEED}_linear/stage1/best_model_${SEED}.pth"
  ANFIS="${LOG}/seed_${SEED}_anfis_r${NUM_RULES}/stage2_anfis_r${NUM_RULES}/best_model_${SEED}.pth"

  if [[ ! -f "$STAGE1" ]]; then
    echo "ERROR: missing Stage-1 checkpoint: $STAGE1" >&2
    echo "       Run exp5.sh for regime '${REGIME}' first." >&2
    exit 1
  fi
  if [[ ! -f "$ANFIS" ]]; then
    echo "ERROR: missing ANFIS checkpoint: $ANFIS" >&2
    echo "       Run exp5.sh for regime '${REGIME}' first." >&2
    exit 1
  fi

  echo "================ Exp 5 large-linear | regime=${REGIME} ================"

  # ── Stage 2 LARGE linear (112->512->200), reuse the existing Stage-1 ──────
  python src/train_sequential.py \
      --classifier linear --hidden_dim "$HIDDEN" --seed "$SEED" \
      --skip_stage1 --stage1_ckpt "$STAGE1" \
      --log_dir "$LOG"

  # ── Re-eval: large linear vs the EXISTING (un-retrained) ANFIS ────────────
  # GT concepts use the SAME source the Stage-1 was trained on (instance_${REGIME}).
  python src/eval_sequential.py \
      --stage1_ckpt "$STAGE1" \
      --linear_ckpt "${LOG}/seed_${SEED}_linear_h${HIDDEN}/stage2_linear_h${HIDDEN}/best_model_${SEED}.pth" \
      --linear_hidden_dim "$HIDDEN" \
      --anfis_ckpt  "$ANFIS" \
      --num_rules   "$NUM_RULES" \
      --concept_label_source "$SRC" \
      --out_dir "${LOG}/eval_h${HIDDEN}"
done

# ── Class-level baseline with the LARGE linear (eval only, no training) ──────
# Reuses Exp 1 Stage-1 + Exp 2 large linear (h512) + Exp 2 ANFIS (k=4).
echo "================ Exp 5 large-linear | class baseline (vs instance_hard GT) ================"
python src/eval_sequential.py \
    --stage1_ckpt outputs/exp1/seed_1_linear/stage1/best_model_1.pth \
    --linear_ckpt outputs/exp2/seed_1_linear_h512/stage2_linear_h512/best_model_1.pth \
    --linear_hidden_dim 512 \
    --anfis_ckpt  outputs/exp2/seed_1_anfis_r4/stage2_anfis_r4/best_model_1.pth \
    --num_rules 4 \
    --concept_label_source instance_hard \
    --out_dir outputs/exp5/class_baseline/eval_h512
