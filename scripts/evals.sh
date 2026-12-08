#!/usr/bin/env bash
# evals.sh — Run all post-training evaluations.
# Edit the checkpoint paths below before running.
# Usage: bash evals.sh

set -euo pipefail

# ── Checkpoints ───────────────────────────────────────────────────────────────
SEED=1
STAGE1_CKPT="outputs/independent/seed_${SEED}/stage1/best_model_${SEED}.pth"
LINEAR_CKPT="outputs/independent/seed_${SEED}/stage2_linear/best_model_${SEED}.pth"
ANFIS_CKPT="outputs/independent/seed_${SEED}/stage2_anfis/best_model_${SEED}.pth"

# ── Shared args ───────────────────────────────────────────────────────────────
DATA_DIR="data/class_attr_data_10"
IMAGE_ROOT="data/CUB_200_2011"
GROUPS_JSON="data/concept_groups_28.json"
NUM_RULES=1

echo "============================================================"
echo " InterventionCBM — Full Evaluation Suite"
echo " Seed: ${SEED}"
echo " Stage1:  ${STAGE1_CKPT}"
echo " Linear:  ${LINEAR_CKPT}"
echo " ANFIS:   ${ANFIS_CKPT}"
echo "============================================================"
echo ""

# ── 1. Sequential pipeline (predicted concepts → C→Y) ─────────────────────────
echo ">>> [1/3] Sequential pipeline eval"
python src/eval_sequential.py \
    --stage1_ckpt  "${STAGE1_CKPT}" \
    --linear_ckpt  "${LINEAR_CKPT}" \
    --anfis_ckpt   "${ANFIS_CKPT}" \
    --num_rules    "${NUM_RULES}" \
    --data_dir     "${DATA_DIR}" \
    --image_root   "${IMAGE_ROOT}" \
    --out_dir      "outputs/eval/sequential"
echo ""

# ── 2. Noise robustness (GT concepts + synthetic noise) ───────────────────────
echo ">>> [2/3] Noise robustness eval"
python src/eval_noise_robustness.py \
    --linear_ckpt  "${LINEAR_CKPT}" \
    --anfis_ckpt   "${ANFIS_CKPT}" \
    --num_rules    "${NUM_RULES}" \
    --data_dir     "${DATA_DIR}" \
    --out_dir      "outputs/eval/noise_robustness" \
    --trials       10
echo ""

# ── 3. TTI curve (predicted concepts, random group interventions) ─────────────
echo ">>> [3/3] Test-time intervention curve"
python src/eval_tti.py \
    --stage1_ckpt    "${STAGE1_CKPT}" \
    --linear_ckpt    "${LINEAR_CKPT}" \
    --anfis_ckpt     "${ANFIS_CKPT}" \
    --num_rules      "${NUM_RULES}" \
    --concept_source predicted \
    --data_dir       "${DATA_DIR}" \
    --image_root     "${IMAGE_ROOT}" \
    --groups_json    "${GROUPS_JSON}" \
    --out_dir        "outputs/eval/tti" \
    --trials         10
echo ""

# ── 4. Confidence calibration (gate strength vs softmax) ──────────────────────
echo ">>> [4/5] Confidence calibration eval"
python src/eval_confidence.py \
    --stage1_ckpt    "${STAGE1_CKPT}" \
    --linear_ckpt    "${LINEAR_CKPT}" \
    --anfis_ckpt     "${ANFIS_CKPT}" \
    --num_rules      "${NUM_RULES}" \
    --data_dir       "${DATA_DIR}" \
    --image_root     "${IMAGE_ROOT}" \
    --out_dir        "outputs/eval/confidence"
echo ""

# ── 5. Targeted TTI (prototype-guided vs weight-guided vs random) ─────────────
echo ">>> [5/5] Targeted intervention eval"
python src/eval_targeted_tti.py \
    --stage1_ckpt    "${STAGE1_CKPT}" \
    --linear_ckpt    "${LINEAR_CKPT}" \
    --anfis_ckpt     "${ANFIS_CKPT}" \
    --num_rules      "${NUM_RULES}" \
    --data_dir       "${DATA_DIR}" \
    --image_root     "${IMAGE_ROOT}" \
    --groups_json    "${GROUPS_JSON}" \
    --out_dir        "outputs/eval/targeted_tti" \
    --trials         5
echo ""

echo "============================================================"
echo " All evals done. Results in outputs/eval/"
echo "============================================================"
