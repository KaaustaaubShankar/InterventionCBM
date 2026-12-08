#!/usr/bin/env bash
# Experiment 11 — Class-level 112-concept sequential pipeline with soft certainty.
#
# Exp 10 used class-level certainty-modulated concepts on the 22-concept subset.
# Exp 11 applies the same certainty modulation to ALL 112 class-level concepts:
# Stage-1 is trained on soft certainty targets (class_cert_soft_112), producing
# soft sigmoid predictions as the n=0 TTI starting vector — identical mechanism
# to Exp 10, just wider bottleneck.
#
# Only small + large variants of linear and DCNFIS are trained (no ANFIS).
#
# Stage-1: InceptionV3 fine-tuned on 112-d soft certainty targets.
# Stage-2: four heads (small linear, large linear h=512, DCNFIS k=1, DCNFIS k=4).
#
# Outputs:
#   outputs/exp11/seq/seed_1_linear/stage1/best_model_1.pth      (shared soft Stage-1)
#   outputs/exp11/seq/seed_<s>_<tag>/stage2_<tag>/best_model_<s>.pth + result.json
#   outputs/exp11/seq/concept_dataset/{train,val,test}/...        (vs class_cert_hard_112)
#   outputs/exp11/seq/eval_{small,large}_seed_<s>/sequential_eval.json
#
# Prerequisite: data/instance_concepts/selected_attr_ids.json must exist
#   (built by: python src/build_instance_labels.py).
#
# Override via env: SEEDS=, RULES_SMALL=, RULES_LARGE=, HIDDEN=, LOG=, LABELS=.
set -euo pipefail

cd "$(dirname "$0")"

SEEDS="${SEEDS:-1 2 3}"
RULES_SMALL="${RULES_SMALL:-1}"
RULES_LARGE="${RULES_LARGE:-4}"
HIDDEN="${HIDDEN:-512}"
LOG="${LOG:-outputs/exp11/seq}"
LABELS="${LABELS:-data/class_cert_112/class_cert_labels_112.pt}"

SRC="class_cert_soft_112"    # soft certainty-modulated 112-d targets (Exp 11)
GT="class_cert_hard_112"     # hard binary for concept-accuracy scoring
STAGE1="${LOG}/seed_1_linear/stage1/best_model_1.pth"

# ── Build 112-d certainty labels on demand (one-time, seconds) ────────────────
if [[ ! -f "$LABELS" ]]; then
    echo "================ building 112-d class_cert labels -> ${LABELS} ================"
    python src/build_class_cert_labels_112.py --out_dir "$(dirname "$LABELS")"
fi

# ── Stage 1 (X→C, 112-output, soft certainty targets) + small linear seed 1 ──
echo "================ Exp 11 | Stage 1 (soft 112-d) + small linear (seed 1) ================"
python src/train_sequential.py \
    --concept_label_source "$SRC" \
    --class_cert_112_labels_path "$LABELS" \
    --classifier linear --seed 1 \
    --log_dir "$LOG"

# ── Cache predicted 112-d concepts (scored vs hard class binary) ───────────────
echo "================ Exp 11 | cache predicted 112-d concepts (vs ${GT}) ================"
python src/make_concept_dataset.py \
    --stage1_ckpt "$STAGE1" \
    --concept_label_source "$GT" \
    --class_cert_112_labels_path "$LABELS" \
    --out_dir "${LOG}/concept_dataset"

# ── Stage 2: {small,large} × {linear,DCNFIS}, seeds 1-3 ──────────────────────
for SEED in $SEEDS; do
    echo "================ Exp 11 | seed=${SEED} | Stage-2 heads ================"

    python src/train_sequential.py --concept_label_source "$SRC" \
        --class_cert_112_labels_path "$LABELS" \
        --classifier dcnfis --num_rules "$RULES_SMALL" --seed "$SEED" \
        --skip_stage1 --stage1_ckpt "$STAGE1" --log_dir "$LOG"

    python src/train_sequential.py --concept_label_source "$SRC" \
        --class_cert_112_labels_path "$LABELS" \
        --classifier dcnfis --num_rules "$RULES_LARGE" --seed "$SEED" \
        --skip_stage1 --stage1_ckpt "$STAGE1" --log_dir "$LOG"

    # Large linear (112 → HIDDEN → 200)
    python src/train_sequential.py --concept_label_source "$SRC" \
        --class_cert_112_labels_path "$LABELS" \
        --classifier linear --hidden_dim "$HIDDEN" --seed "$SEED" \
        --skip_stage1 --stage1_ckpt "$STAGE1" --log_dir "$LOG"

    # Small linear — seed 1 already trained with Stage 1 above
    if [ "$SEED" != "1" ]; then
        python src/train_sequential.py --concept_label_source "$SRC" \
            --class_cert_112_labels_path "$LABELS" \
            --classifier linear --seed "$SEED" \
            --skip_stage1 --stage1_ckpt "$STAGE1" --log_dir "$LOG"
    fi
done

# ── Eval each seed (scored vs class_cert_hard_112) ────────────────────────────
for SEED in $SEEDS; do
    echo "================ Exp 11 | seed=${SEED} | eval small ================"
    python src/eval_sequential.py \
        --stage1_ckpt "$STAGE1" \
        --concept_label_source "$GT" \
        --class_cert_112_labels_path "$LABELS" \
        --linear_ckpt "${LOG}/seed_${SEED}_linear/stage2_linear/best_model_${SEED}.pth" \
        --dcnfis_ckpt "${LOG}/seed_${SEED}_dcnfis_r${RULES_SMALL}/stage2_dcnfis_r${RULES_SMALL}/best_model_${SEED}.pth" \
        --dcnfis_num_rules "$RULES_SMALL" \
        --out_dir "${LOG}/eval_small_seed_${SEED}"

    echo "================ Exp 11 | seed=${SEED} | eval large ================"
    python src/eval_sequential.py \
        --stage1_ckpt "$STAGE1" \
        --concept_label_source "$GT" \
        --class_cert_112_labels_path "$LABELS" \
        --linear_ckpt "${LOG}/seed_${SEED}_linear_h${HIDDEN}/stage2_linear_h${HIDDEN}/best_model_${SEED}.pth" \
        --linear_hidden_dim "$HIDDEN" \
        --dcnfis_ckpt "${LOG}/seed_${SEED}_dcnfis_r${RULES_LARGE}/stage2_dcnfis_r${RULES_LARGE}/best_model_${SEED}.pth" \
        --dcnfis_num_rules "$RULES_LARGE" \
        --out_dir "${LOG}/eval_large_seed_${SEED}"
done

echo "================ Exp 11 train+eval done -> ${LOG}  (run tti_exp11.sh for TTI) ================"
