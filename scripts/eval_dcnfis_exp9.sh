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