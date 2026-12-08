for SEED in 1 2 3; do
  # Small linear vs small ANFIS vs small DCNFIS (k=1)
  python src/eval_sequential.py \
      --stage1_ckpt outputs/exp1/seed_1_linear/stage1/best_model_1.pth \
      --linear_ckpt outputs/exp2/seed_${SEED}_linear/stage2_linear/best_model_${SEED}.pth \
      --anfis_ckpt  outputs/exp2/seed_${SEED}_anfis_r1/stage2_anfis_r1/best_model_${SEED}.pth \
      --num_rules 1 \
      --dcnfis_ckpt outputs/exp2/seed_${SEED}_dcnfis_r1/stage2_dcnfis_r1/best_model_${SEED}.pth \
      --dcnfis_num_rules 1 \
      --out_dir outputs/exp2/eval_r1_seed_${SEED}

  # Large linear vs large ANFIS vs large DCNFIS (k=4)
  python src/eval_sequential.py \
      --stage1_ckpt outputs/exp1/seed_1_linear/stage1/best_model_1.pth \
      --linear_ckpt outputs/exp2/seed_${SEED}_linear_h512/stage2_linear_h512/best_model_${SEED}.pth \
      --linear_hidden_dim 512 \
      --anfis_ckpt  outputs/exp2/seed_${SEED}_anfis_r4/stage2_anfis_r4/best_model_${SEED}.pth \
      --num_rules 4 \
      --dcnfis_ckpt outputs/exp2/seed_${SEED}_dcnfis_r4/stage2_dcnfis_r4/best_model_${SEED}.pth \
      --dcnfis_num_rules 4 \
      --out_dir outputs/exp2/eval_r4_seed_${SEED}
done