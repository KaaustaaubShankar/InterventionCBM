for SEED in 1 2 3; do
  python src/train_sequential.py \
      --classifier anfis --num_rules 1 --seed $SEED \
      --skip_stage1 \
      --stage1_ckpt outputs/exp1/seed_1_linear/stage1/best_model_1.pth \
      --log_dir outputs/exp2
  # → outputs/exp2/seed_${SEED}_anfis_r1/stage2_anfis_r1/best_model_${SEED}.pth
done