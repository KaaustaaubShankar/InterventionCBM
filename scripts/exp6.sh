#!/usr/bin/env bash
# Experiment 6 — Frozen-backbone instance-level CBM with LARGE Stage-2 heads.
#
# Like Exp 5 (instance-level concept targets), but Stage-1 is a LINEAR PROBE:
# the ImageNet-pretrained InceptionV3 backbone is FROZEN (--freeze_backbone) and
# only the concept head(s) are trained. On top of that single frozen Stage-1 we
# train all three LARGE Stage-2 heads and evaluate them together:
#
#   large linear (112 -> 512 -> 200 MLP)   --classifier linear --hidden_dim 512
#   large ANFIS  (k=4 rules)               --classifier anfis  --num_rules 4
#   large DCNFIS (k=4 rules)               --classifier dcnfis --num_rules 4
#
# Prerequisite (one-time, CPU, fast):
#   python src/build_instance_labels.py
#     -> data/instance_concepts/{instance_labels.pt, selected_attr_ids.json}
#
# NOTE: with the backbone frozen, Stage-1 trains only the concept head, so it is
# far cheaper than Exp 5's end-to-end fine-tune. Stage-2 + eval are cheap too.
#
# Outputs are namespaced by regime (hard/soft):
#   outputs/exp6/<regime>/seed_1_linear_h512/stage1/best_model_1.pth             (frozen Stage-1)
#   outputs/exp6/<regime>/seed_1_linear_h512/stage2_linear_h512/best_model_1.pth (large linear)
#   outputs/exp6/<regime>/seed_1_anfis_r4/stage2_anfis_r4/best_model_1.pth       (large ANFIS)
#   outputs/exp6/<regime>/seed_1_dcnfis_r4/stage2_dcnfis_r4/best_model_1.pth     (large DCNFIS)
#   outputs/exp6/<regime>/eval/sequential_eval.json
#
# Override defaults via env: SEED=, NUM_RULES=, HIDDEN=, REGIMES="hard soft".
set -euo pipefail

SEED="${SEED:-1}"
NUM_RULES="${NUM_RULES:-4}"
HIDDEN="${HIDDEN:-512}"
REGIMES="${REGIMES:-hard soft}"

for REGIME in $REGIMES; do
  SRC="instance_${REGIME}"
  LOG="outputs/exp6/${REGIME}"
  # Stage-1 is trained by the first (large-linear) call, so it lives under that head's dir.
  STAGE1="${LOG}/seed_${SEED}_linear_h${HIDDEN}/stage1/best_model_${SEED}.pth"

  echo "================ Exp 6 | regime=${REGIME} (${SRC}) | FROZEN backbone ================"

  # ── Stage 1 (X→C, FROZEN backbone, instance labels) + Stage 2 LARGE linear ──
  python src/train_sequential.py \
      --concept_label_source "$SRC" --freeze_backbone \
      --classifier linear --hidden_dim "$HIDDEN" --seed "$SEED" \
      --log_dir "$LOG"

  # ── Stage 2 LARGE ANFIS (k=4) — reuse the frozen Stage-1 just trained ───────
  python src/train_sequential.py \
      --classifier anfis --num_rules "$NUM_RULES" --seed "$SEED" \
      --skip_stage1 --stage1_ckpt "$STAGE1" \
      --log_dir "$LOG"

  # ── Stage 2 LARGE DCNFIS (k=4) — reuse the frozen Stage-1 just trained ──────
  python src/train_sequential.py \
      --classifier dcnfis --num_rules "$NUM_RULES" --seed "$SEED" \
      --skip_stage1 --stage1_ckpt "$STAGE1" \
      --log_dir "$LOG"

  # ── Evaluate all three heads together (GT matches the training regime) ──────
  python src/eval_sequential.py \
      --stage1_ckpt "$STAGE1" \
      --linear_ckpt "${LOG}/seed_${SEED}_linear_h${HIDDEN}/stage2_linear_h${HIDDEN}/best_model_${SEED}.pth" \
      --linear_hidden_dim "$HIDDEN" \
      --anfis_ckpt  "${LOG}/seed_${SEED}_anfis_r${NUM_RULES}/stage2_anfis_r${NUM_RULES}/best_model_${SEED}.pth" \
      --num_rules   "$NUM_RULES" \
      --dcnfis_ckpt "${LOG}/seed_${SEED}_dcnfis_r${NUM_RULES}/stage2_dcnfis_r${NUM_RULES}/best_model_${SEED}.pth" \
      --dcnfis_num_rules "$NUM_RULES" \
      --concept_label_source "$SRC" \
      --out_dir "${LOG}/eval"
done
