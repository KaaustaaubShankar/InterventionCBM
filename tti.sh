STAGE1=outputs/exp1/seed_1_linear/stage1/best_model_1.pth

# ── Small linear ──────────────────────────────────────────────────────────
for SEED in 1 2 3; do
  python src/tti.py \
    --stage1_ckpts $STAGE1 \
    --stage2_ckpts outputs/exp2/seed_${SEED}_linear/stage2_linear/best_model_${SEED}.pth \
    --classifier_kind linear \
    --mode random --n_trials 5 --use_invisible --class_level \
    --out_dir outputs/exp4/tti/small_linear_seed${SEED}
done

# ── Small ANFIS (k=1) ─────────────────────────────────────────────────────
for SEED in 1 2 3; do
  python src/tti.py \
    --stage1_ckpts $STAGE1 \
    --stage2_ckpts outputs/exp2/seed_${SEED}_anfis_r1/stage2_anfis_r1/best_model_${SEED}.pth \
    --classifier_kind anfis --num_rules 1 \
    --mode random --n_trials 5 --use_invisible --class_level \
    --out_dir outputs/exp4/tti/small_anfis_r1_seed${SEED}
done

# ── Large linear (h=512) ──────────────────────────────────────────────────
for SEED in 1 2 3; do
  python src/tti.py \
    --stage1_ckpts $STAGE1 \
    --stage2_ckpts outputs/exp2/seed_${SEED}_linear_h512/stage2_linear_h512/best_model_${SEED}.pth \
    --classifier_kind mlp --linear_hidden_dim 512 \
    --mode random --n_trials 5 --use_invisible --class_level \
    --out_dir outputs/exp4/tti/large_linear_h512_seed${SEED}
done

# ── Large ANFIS (k=4) ─────────────────────────────────────────────────────
for SEED in 1 2 3; do
  python src/tti.py \
    --stage1_ckpts $STAGE1 \
    --stage2_ckpts outputs/exp2/seed_${SEED}_anfis_r4/stage2_anfis_r4/best_model_${SEED}.pth \
    --classifier_kind anfis --num_rules 4 \
    --mode random --n_trials 5 --use_invisible --class_level \
    --out_dir outputs/exp4/tti/large_anfis_r4_seed${SEED}
done