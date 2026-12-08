#!/usr/bin/env bash
# Experiment 9 — Sequential pipeline on the 22-concept bottleneck (TRAIN + EVAL).
#
# Re-runs Experiments 1-3 (the X->C->Y sequential pipeline) but with the concept
# bottleneck RESTRICTED to the same 22 interpretable concepts (7 attribute groups)
# used in Experiment 8:
#
#   has_bill_shape    0,1,2,3        has_head_pattern  37,38
#   has_breast_color  39,40,41,42,43,44   has_bill_length  51,52
#   has_wing_shape    76,77          has_tail_pattern  86,87,88
#   has_bill_color    99,100,101                      -> 22 concepts
#
# Unlike Exp 8 (independent / GT-concept ceiling, no backbone), Exp 9 is the
# SEQUENTIAL setting: Stage 1 is RETRAINED as a dedicated 22-output InceptionV3
# (not the 112-output Exp 1 backbone sliced — that would leak the other 90
# concepts), and the Stage-2 heads are trained on its PREDICTED 22-d concepts.
# Relationship: Exp 8 : Exp 9 :: Exp 7 : Exp 1-4.
#
# The --concept_indices flag drives every stage (Stage-1 head width + sliced GT
# targets, Stage-2 head width, cached vectors, eval). Stage 1 is trained ONCE
# (seed 1) and reused by all Stage-2 heads/seeds via --skip_stage1.
#
# Sub-experiments (training + eval):
#   9.1  baseline    small linear (seed 1) + cache predicted 22-d concepts
#   9.2  scale comp  {small,large} x {linear,ANFIS,DCNFIS}, seeds 1-3
#   9.3  main table  eval_sequential per seed (linear vs ANFIS vs DCNFIS)
#
# The 9.4 interventions (group TTI over the 7 groups + plot_tti) live in
# tti_exp9.sh, which assumes the heads trained here already exist.
#
# Outputs:
#   outputs/exp9/seed_1_linear/stage1/best_model_1.pth                 (22-output Stage-1)
#   outputs/exp9/seed_<s>_<tag>/stage2_<tag>/best_model_<s>.pth        (Stage-2 heads + result.json)
#   outputs/exp9/concept_dataset/{train,val,test}/...                  (cached 22-d concepts)
#   outputs/exp9/eval_r{1,4}_seed_<s>/sequential_eval.json            (9.3 numbers)
#
# Override via env: SEEDS="1 2 3", RULES_SMALL=, RULES_LARGE=, HIDDEN=, SUBSET=, LOG=.
set -euo pipefail

cd "$(dirname "$0")"   # repo root, so relative data/ paths resolve

SEEDS="${SEEDS:-1 2 3}"
RULES_SMALL="${RULES_SMALL:-1}"      # small ANFIS/DCNFIS: k=1
RULES_LARGE="${RULES_LARGE:-4}"      # large ANFIS/DCNFIS: k=4
HIDDEN="${HIDDEN:-512}"              # large linear: 22 -> 512 -> 200
LOG="${LOG:-outputs/exp9}"
# The 22 interpretable columns (0-indexed into the 112-vector).
SUBSET="${SUBSET:-0,1,2,3,37,38,39,40,41,42,43,44,51,52,76,77,86,87,88,99,100,101}"

STAGE1="${LOG}/seed_1_linear/stage1/best_model_1.pth"

# ── 9.1  Stage 1 (X->C, 22-output) + small linear (seed 1) ───────────────────
echo "================ Exp 9.1 | Stage 1 (22-output) + small linear (seed 1) ================"
python src/train_sequential.py \
    --classifier linear --seed 1 \
    --concept_indices "$SUBSET" \
    --log_dir "$LOG"

# Cache predicted 22-d concept vectors for all splits (reused downstream).
echo "================ Exp 9.1 | cache predicted 22-d concepts ================"
python src/make_concept_dataset.py \
    --stage1_ckpt "$STAGE1" \
    --concept_indices "$SUBSET" \
    --out_dir "${LOG}/concept_dataset"

# ── 9.2  Scale comparison: {small,large} x {linear,ANFIS,DCNFIS}, seeds 1-3 ──
for SEED in $SEEDS; do
  echo "================ Exp 9.2 | seed=${SEED} | Stage-2 heads (reuse Stage-1) ================"

  # small ANFIS (k=1) / large ANFIS (k=4)
  python src/train_sequential.py \
      --classifier anfis --num_rules "$RULES_SMALL" --seed "$SEED" \
      --skip_stage1 --stage1_ckpt "$STAGE1" --concept_indices "$SUBSET" --log_dir "$LOG"
  python src/train_sequential.py \
      --classifier anfis --num_rules "$RULES_LARGE" --seed "$SEED" \
      --skip_stage1 --stage1_ckpt "$STAGE1" --concept_indices "$SUBSET" --log_dir "$LOG"

  # small DCNFIS (k=1) / large DCNFIS (k=4)
  python src/train_sequential.py \
      --classifier dcnfis --num_rules "$RULES_SMALL" --seed "$SEED" \
      --skip_stage1 --stage1_ckpt "$STAGE1" --concept_indices "$SUBSET" --log_dir "$LOG"
  python src/train_sequential.py \
      --classifier dcnfis --num_rules "$RULES_LARGE" --seed "$SEED" \
      --skip_stage1 --stage1_ckpt "$STAGE1" --concept_indices "$SUBSET" --log_dir "$LOG"

  # large linear (22 -> 512 -> 200)
  python src/train_sequential.py \
      --classifier linear --hidden_dim "$HIDDEN" --seed "$SEED" \
      --skip_stage1 --stage1_ckpt "$STAGE1" --concept_indices "$SUBSET" --log_dir "$LOG"

  # small linear — seed 1 already trained with Stage 1 in 9.1
  if [ "$SEED" != "1" ]; then
    python src/train_sequential.py \
        --classifier linear --seed "$SEED" \
        --skip_stage1 --stage1_ckpt "$STAGE1" --concept_indices "$SUBSET" --log_dir "$LOG"
  fi
done

# ── 9.3  Main results: eval each seed (small trio, large trio) ────────────────
for SEED in $SEEDS; do
  echo "================ Exp 9.3 | seed=${SEED} | eval small (linear/ANFIS/DCNFIS k=${RULES_SMALL}) ================"
  python src/eval_sequential.py \
      --stage1_ckpt "$STAGE1" --concept_indices "$SUBSET" \
      --linear_ckpt "${LOG}/seed_${SEED}_linear/stage2_linear/best_model_${SEED}.pth" \
      --anfis_ckpt  "${LOG}/seed_${SEED}_anfis_r${RULES_SMALL}/stage2_anfis_r${RULES_SMALL}/best_model_${SEED}.pth" \
      --num_rules   "$RULES_SMALL" \
      --dcnfis_ckpt "${LOG}/seed_${SEED}_dcnfis_r${RULES_SMALL}/stage2_dcnfis_r${RULES_SMALL}/best_model_${SEED}.pth" \
      --dcnfis_num_rules "$RULES_SMALL" \
      --out_dir "${LOG}/eval_r${RULES_SMALL}_seed_${SEED}"

  echo "================ Exp 9.3 | seed=${SEED} | eval large (linear h=${HIDDEN} / ANFIS / DCNFIS k=${RULES_LARGE}) ================"
  python src/eval_sequential.py \
      --stage1_ckpt "$STAGE1" --concept_indices "$SUBSET" \
      --linear_ckpt "${LOG}/seed_${SEED}_linear_h${HIDDEN}/stage2_linear_h${HIDDEN}/best_model_${SEED}.pth" \
      --linear_hidden_dim "$HIDDEN" \
      --anfis_ckpt  "${LOG}/seed_${SEED}_anfis_r${RULES_LARGE}/stage2_anfis_r${RULES_LARGE}/best_model_${SEED}.pth" \
      --num_rules   "$RULES_LARGE" \
      --dcnfis_ckpt "${LOG}/seed_${SEED}_dcnfis_r${RULES_LARGE}/stage2_dcnfis_r${RULES_LARGE}/best_model_${SEED}.pth" \
      --dcnfis_num_rules "$RULES_LARGE" \
      --out_dir "${LOG}/eval_r${RULES_LARGE}_seed_${SEED}"
done

echo "================ Exp 9 train+eval done -> ${LOG}  (run tti_exp9.sh for 9.4) ================"
