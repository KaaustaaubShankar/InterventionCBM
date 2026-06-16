#!/usr/bin/env bash
# Experiment 5: Instance-Level Concepts with Visibility (Soft vs Hard).
#
# Retrains the Stage-1 concept predictor on per-image INSTANCE-level concept
# targets — HARD (binary present/visible) vs SOFT (certainty-graded) — on the
# SAME canonical 112 attributes used by Exp 1-4, and compares the downstream
# label accuracy against the class-level baseline (Exp 1/3).
#
# Prerequisite (one-time, CPU, fast):
#   python src/build_instance_labels.py
#     → data/instance_concepts/{instance_labels.pt, selected_attr_ids.json}
#
# NOTE: Stage-1 is InceptionV3 fine-tuned end-to-end and is the expensive part —
# run this on a GPU box. Stage-2 (linear + ANFIS) and eval are cheap.
#
# Outputs are namespaced by regime:
#   outputs/exp5/<hard|soft>/seed_1_linear/stage1/best_model_1.pth
#   outputs/exp5/<hard|soft>/seed_1_linear/stage2_linear/best_model_1.pth
#   outputs/exp5/<hard|soft>/seed_1_anfis_r4/stage2_anfis_r4/best_model_1.pth
#   outputs/exp5/<hard|soft>/eval/sequential_eval.json
set -euo pipefail

SEED=1
NUM_RULES=4
REGIMES="${REGIMES:-hard soft}"

for REGIME in $REGIMES; do
  SRC="instance_${REGIME}"
  LOG="outputs/exp5/${REGIME}"
  STAGE1="${LOG}/seed_${SEED}_linear/stage1/best_model_${SEED}.pth"

  echo "================ Exp 5 | regime=${REGIME} (${SRC}) ================"

  # ── Stage 1 (X→C on instance labels) + Stage 2 linear (C→Y) ──────────────
  python src/train_sequential.py \
      --concept_label_source "$SRC" \
      --classifier linear --seed "$SEED" \
      --log_dir "$LOG"

  # ── Stage 2 ANFIS (k=4) — reuse the Stage-1 just trained ─────────────────
  python src/train_sequential.py \
      --classifier anfis --num_rules "$NUM_RULES" --seed "$SEED" \
      --skip_stage1 --stage1_ckpt "$STAGE1" \
      --log_dir "$LOG"

  # ── Cache predicted concepts (GT matches the training regime's source) ───
  python src/make_concept_dataset.py \
      --stage1_ckpt "$STAGE1" \
      --concept_label_source "$SRC" \
      --out_dir "${LOG}/concept_dataset"

  # ── Evaluate: concept acc, GT acc, pred acc, gap (linear + ANFIS) ────────
  # GT concepts use the SAME source the Stage-1 was trained on, so the soft
  # head is scored against in-distribution (soft) GT, not binary hard GT.
  python src/eval_sequential.py \
      --stage1_ckpt "$STAGE1" \
      --linear_ckpt "${LOG}/seed_${SEED}_linear/stage2_linear/best_model_${SEED}.pth" \
      --anfis_ckpt  "${LOG}/seed_${SEED}_anfis_r${NUM_RULES}/stage2_anfis_r${NUM_RULES}/best_model_${SEED}.pth" \
      --num_rules   "$NUM_RULES" \
      --concept_label_source "$SRC" \
      --out_dir "${LOG}/eval"
done

# ── Class-level baseline scored against the SAME instance_hard GT ───────────
# (reuses the Exp 1 Stage-1 model; no retraining)
echo "================ Exp 5 | class-level baseline (vs instance_hard GT) ================"
python src/eval_sequential.py \
    --stage1_ckpt outputs/exp1/seed_1_linear/stage1/best_model_1.pth \
    --linear_ckpt outputs/exp2/seed_1_linear/stage2_linear/best_model_1.pth \
    --anfis_ckpt  outputs/exp2/seed_1_anfis_r4/stage2_anfis_r4/best_model_1.pth \
    --num_rules 4 \
    --concept_label_source instance_hard \
    --out_dir outputs/exp5/class_baseline/eval
