#!/usr/bin/env bash
# Experiment 10.2 — Sequential pipeline with SOFT certainty Stage-1 targets.
#
# The Exp 9 sequential pipeline, but certainty enters as soft Stage-1 targets:
# retrain the 22-output InceptionV3 Stage-1 to regress the certainty-modulated
# soft concepts (BCE-with-logits on soft targets — the Exp 5 "soft" mechanism, no
# loss change), then train all 6 Stage-2 heads on its PREDICTED 22-d concepts.
#
# Unlike Exp 9 (--concept_indices slices the 112-vector at every stage), Exp 10's
# source is the NATIVE 22-d class_cert table, so NO --concept_indices anywhere —
# --concept_label_source class_cert_soft drives the 22-output head + soft targets.
# Every Stage-2 invocation also passes it so the native subset (22) is resolved.
#
# Concept accuracy is cached + scored against the native 22-d HARD class binary
# (class_cert_hard), comparable to Exp 9's 96.48% Stage-1 ceiling.
#
# Sub-experiments:
#   Stage 1 (soft) + small linear (seed 1)        -> reused by all heads/seeds
#   {small,large} x {linear,ANFIS,DCNFIS}, seeds 1-3
#   cache predicted 22-d concepts (vs class_cert_hard)
#   eval_sequential per seed (small trio / large trio)
#
# Outputs:
#   outputs/exp10/seq/seed_1_linear/stage1/best_model_1.pth        (22-output soft Stage-1)
#   outputs/exp10/seq/seed_<s>_<tag>/stage2_<tag>/best_model_<s>.pth + result.json
#   outputs/exp10/seq/concept_dataset/{train,val,test}/...         (vs class_cert_hard)
#   outputs/exp10/seq/eval_r{1,4}_seed_<s>/sequential_eval.json
#
# Prerequisite: data/class_cert/class_cert_labels.pt (built on demand here).
# Override via env: SEEDS="1 2 3", RULES_SMALL=, RULES_LARGE=, HIDDEN=, LOG=, LABELS=.
set -euo pipefail

cd "$(dirname "$0")"   # repo root, so relative data/ paths resolve

SEEDS="${SEEDS:-1 2 3}"
RULES_SMALL="${RULES_SMALL:-1}"
RULES_LARGE="${RULES_LARGE:-4}"
HIDDEN="${HIDDEN:-512}"
LOG="${LOG:-outputs/exp10/seq}"
LABELS="${LABELS:-data/class_cert/class_cert_labels.pt}"

SRC="class_cert_soft"           # Stage-1 soft targets + native-22 resolution
GT="class_cert_hard"            # cache/eval concept accuracy vs the hard class binary
STAGE1="${LOG}/seed_1_linear/stage1/best_model_1.pth"

# Build the native 22-d labels on demand (one-time, seconds).
if [[ ! -f "$LABELS" ]]; then
  echo "================ building native 22-d class_cert labels -> ${LABELS} ================"
  python src/build_class_cert_labels.py --out_dir "$(dirname "$LABELS")"
fi

# ── 10.2  Stage 1 (X->C, 22-output, SOFT targets) + small linear (seed 1) ────
echo "================ Exp 10.2 | Stage 1 (soft, 22-output) + small linear (seed 1) ================"
python src/train_sequential.py \
    --concept_label_source "$SRC" --class_cert_labels_path "$LABELS" \
    --classifier linear --seed 1 \
    --log_dir "$LOG"

# Cache predicted 22-d concept vectors, scored vs the hard class binary.
echo "================ Exp 10.2 | cache predicted 22-d concepts (vs ${GT}) ================"
python src/make_concept_dataset.py \
    --stage1_ckpt "$STAGE1" \
    --concept_label_source "$GT" --class_cert_labels_path "$LABELS" \
    --out_dir "${LOG}/concept_dataset"

# ── 10.2  Scale comparison: {small,large} x {linear,ANFIS,DCNFIS}, seeds 1-3 ──
for SEED in $SEEDS; do
  echo "================ Exp 10.2 | seed=${SEED} | Stage-2 heads (reuse soft Stage-1) ================"

  for K in "$RULES_SMALL" "$RULES_LARGE"; do
    python src/train_sequential.py --concept_label_source "$SRC" --class_cert_labels_path "$LABELS" \
        --classifier anfis  --num_rules "$K" --seed "$SEED" \
        --skip_stage1 --stage1_ckpt "$STAGE1" --log_dir "$LOG"
    python src/train_sequential.py --concept_label_source "$SRC" --class_cert_labels_path "$LABELS" \
        --classifier dcnfis --num_rules "$K" --seed "$SEED" \
        --skip_stage1 --stage1_ckpt "$STAGE1" --log_dir "$LOG"
  done

  # large linear (22 -> HIDDEN -> 200)
  python src/train_sequential.py --concept_label_source "$SRC" --class_cert_labels_path "$LABELS" \
      --classifier linear --hidden_dim "$HIDDEN" --seed "$SEED" \
      --skip_stage1 --stage1_ckpt "$STAGE1" --log_dir "$LOG"

  # small linear — seed 1 already trained with Stage 1 above
  if [ "$SEED" != "1" ]; then
    python src/train_sequential.py --concept_label_source "$SRC" --class_cert_labels_path "$LABELS" \
        --classifier linear --seed "$SEED" \
        --skip_stage1 --stage1_ckpt "$STAGE1" --log_dir "$LOG"
  fi
done

# ── 10.2  Eval each seed (small trio, large trio), scored vs class_cert_hard ──
for SEED in $SEEDS; do
  echo "================ Exp 10.2 | seed=${SEED} | eval small (linear/ANFIS/DCNFIS k=${RULES_SMALL}) ================"
  python src/eval_sequential.py \
      --stage1_ckpt "$STAGE1" \
      --concept_label_source "$GT" --class_cert_labels_path "$LABELS" \
      --linear_ckpt "${LOG}/seed_${SEED}_linear/stage2_linear/best_model_${SEED}.pth" \
      --anfis_ckpt  "${LOG}/seed_${SEED}_anfis_r${RULES_SMALL}/stage2_anfis_r${RULES_SMALL}/best_model_${SEED}.pth" \
      --num_rules   "$RULES_SMALL" \
      --dcnfis_ckpt "${LOG}/seed_${SEED}_dcnfis_r${RULES_SMALL}/stage2_dcnfis_r${RULES_SMALL}/best_model_${SEED}.pth" \
      --dcnfis_num_rules "$RULES_SMALL" \
      --out_dir "${LOG}/eval_r${RULES_SMALL}_seed_${SEED}"

  echo "================ Exp 10.2 | seed=${SEED} | eval large (linear h=${HIDDEN} / ANFIS / DCNFIS k=${RULES_LARGE}) ================"
  python src/eval_sequential.py \
      --stage1_ckpt "$STAGE1" \
      --concept_label_source "$GT" --class_cert_labels_path "$LABELS" \
      --linear_ckpt "${LOG}/seed_${SEED}_linear_h${HIDDEN}/stage2_linear_h${HIDDEN}/best_model_${SEED}.pth" \
      --linear_hidden_dim "$HIDDEN" \
      --anfis_ckpt  "${LOG}/seed_${SEED}_anfis_r${RULES_LARGE}/stage2_anfis_r${RULES_LARGE}/best_model_${SEED}.pth" \
      --num_rules   "$RULES_LARGE" \
      --dcnfis_ckpt "${LOG}/seed_${SEED}_dcnfis_r${RULES_LARGE}/stage2_dcnfis_r${RULES_LARGE}/best_model_${SEED}.pth" \
      --dcnfis_num_rules "$RULES_LARGE" \
      --out_dir "${LOG}/eval_r${RULES_LARGE}_seed_${SEED}"
done

echo "================ Exp 10.2 train+eval done -> ${LOG}  (run tti_exp10.sh for 10.4) ================"
