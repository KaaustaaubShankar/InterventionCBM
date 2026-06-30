#!/usr/bin/env bash
# Experiment 11 — Class-level 112-concept sequential pipeline (Exp 10 methodology).
#
# Exp 5 used instance-level concepts (per-image hard/soft).
# Exp 10 used class-level certainty-modulated concepts (22-d subset, soft targets).
# Exp 11 uses class-level binary concepts across ALL 112 attributes, trained with
# the same sequential pipeline as Exp 10 (shared Stage-1, seeds 1-3).
#
# Only small + large variants of linear and DCNFIS are trained (no ANFIS).
#
# Stage-1: InceptionV3 fine-tuned to predict 112 binary class-level concepts.
# Stage-2: four heads (small linear, large linear h=512, DCNFIS k=1, DCNFIS k=4).
#
# Outputs:
#   outputs/exp11/seq/seed_1_linear/stage1/best_model_1.pth      (shared Stage-1)
#   outputs/exp11/seq/seed_<s>_<tag>/stage2_<tag>/best_model_<s>.pth + result.json
#   outputs/exp11/seq/concept_dataset/{train,val,test}/...
#   outputs/exp11/seq/eval_{small,large}_seed_<s>/sequential_eval.json
#
# Prerequisite: none (class-level labels come from data/class_attr_data_10/).
#
# Override via env: SEEDS=, RULES_SMALL=, RULES_LARGE=, HIDDEN=, LOG=.
set -euo pipefail

cd "$(dirname "$0")"

SEEDS="${SEEDS:-1 2 3}"
RULES_SMALL="${RULES_SMALL:-1}"
RULES_LARGE="${RULES_LARGE:-4}"
HIDDEN="${HIDDEN:-512}"
LOG="${LOG:-outputs/exp11/seq}"

SRC="class"        # 112 binary class-level concept labels
STAGE1="${LOG}/seed_1_linear/stage1/best_model_1.pth"

# ── Stage 1 (X→C, 112-output, class-level binary) + small linear seed 1 ──────
echo "================ Exp 11 | Stage 1 (class-level 112) + small linear (seed 1) ================"
python src/train_sequential.py \
    --concept_label_source "$SRC" \
    --classifier linear --seed 1 \
    --log_dir "$LOG"

# ── Cache predicted 112-d concept vectors (scored vs class-level GT) ──────────
echo "================ Exp 11 | cache predicted 112-d concepts ================"
python src/make_concept_dataset.py \
    --stage1_ckpt "$STAGE1" \
    --concept_label_source "$SRC" \
    --out_dir "${LOG}/concept_dataset"

# ── Stage 2: {small,large} × {linear,DCNFIS}, seeds 1-3 ──────────────────────
for SEED in $SEEDS; do
    echo "================ Exp 11 | seed=${SEED} | Stage-2 heads ================"

    # DCNFIS small (k=RULES_SMALL) and large (k=RULES_LARGE)
    python src/train_sequential.py --concept_label_source "$SRC" \
        --classifier dcnfis --num_rules "$RULES_SMALL" --seed "$SEED" \
        --skip_stage1 --stage1_ckpt "$STAGE1" --log_dir "$LOG"

    python src/train_sequential.py --concept_label_source "$SRC" \
        --classifier dcnfis --num_rules "$RULES_LARGE" --seed "$SEED" \
        --skip_stage1 --stage1_ckpt "$STAGE1" --log_dir "$LOG"

    # Large linear (112 → HIDDEN → 200)
    python src/train_sequential.py --concept_label_source "$SRC" \
        --classifier linear --hidden_dim "$HIDDEN" --seed "$SEED" \
        --skip_stage1 --stage1_ckpt "$STAGE1" --log_dir "$LOG"

    # Small linear — seed 1 already trained with Stage 1 above
    if [ "$SEED" != "1" ]; then
        python src/train_sequential.py --concept_label_source "$SRC" \
            --classifier linear --seed "$SEED" \
            --skip_stage1 --stage1_ckpt "$STAGE1" --log_dir "$LOG"
    fi
done

# ── Eval each seed: small (linear / DCNFIS k=RULES_SMALL) ────────────────────
for SEED in $SEEDS; do
    echo "================ Exp 11 | seed=${SEED} | eval small ================"
    python src/eval_sequential.py \
        --stage1_ckpt "$STAGE1" \
        --concept_label_source "$SRC" \
        --linear_ckpt "${LOG}/seed_${SEED}_linear/stage2_linear/best_model_${SEED}.pth" \
        --dcnfis_ckpt "${LOG}/seed_${SEED}_dcnfis_r${RULES_SMALL}/stage2_dcnfis_r${RULES_SMALL}/best_model_${SEED}.pth" \
        --dcnfis_num_rules "$RULES_SMALL" \
        --out_dir "${LOG}/eval_small_seed_${SEED}"

    echo "================ Exp 11 | seed=${SEED} | eval large ================"
    python src/eval_sequential.py \
        --stage1_ckpt "$STAGE1" \
        --concept_label_source "$SRC" \
        --linear_ckpt "${LOG}/seed_${SEED}_linear_h${HIDDEN}/stage2_linear_h${HIDDEN}/best_model_${SEED}.pth" \
        --linear_hidden_dim "$HIDDEN" \
        --dcnfis_ckpt "${LOG}/seed_${SEED}_dcnfis_r${RULES_LARGE}/stage2_dcnfis_r${RULES_LARGE}/best_model_${SEED}.pth" \
        --dcnfis_num_rules "$RULES_LARGE" \
        --out_dir "${LOG}/eval_large_seed_${SEED}"
done

echo "================ Exp 11 train+eval done -> ${LOG}  (run tti_exp11.sh for TTI) ================"
