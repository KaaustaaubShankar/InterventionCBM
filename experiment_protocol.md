# Experiment Protocol: ANFIS-CBM for Human-Centric Interpretable Learning

## Experiment 1: Replication Baseline

Replicate the original CBM paper with a linear label predictor in the sequential setting. This is the credibility anchor and establishes the baseline gap numbers.

**Models**: Linear label predictor (c → y)  
**Training setting**: Sequential — concept predictor trained first on GT concepts, label predictor then trained on predicted concepts  
**Concept predictor**: InceptionV3 pretrained on ImageNet, fine-tuned end-to-end  

Save concept predictions (logits and probabilities) on train, val, and test sets once after training the concept predictor. All subsequent label predictor experiments reuse these frozen predictions so comparisons are on identical inputs.

**Metrics**:
- Concept accuracy
- Label accuracy with GT concepts
- Label accuracy with predicted concepts
- Gap (GT acc − pred acc)

### Commands

```bash
# Train stage 1 (X→C) + stage 2 (C→Y, linear)
python src/train_sequential.py \
    --classifier linear --seed 1 \
    --log_dir outputs/exp1
# Checkpoints:
#   Stage 1 → outputs/exp1/seed_1_linear/stage1/best_model_1.pth
#   Stage 2 → outputs/exp1/seed_1_linear/stage2_linear/best_model_1.pth

# Cache predicted concept vectors for all splits (reused by all later experiments)
python src/make_concept_dataset.py \
    --stage1_ckpt outputs/exp1/seed_1_linear/stage1/best_model_1.pth \
    --out_dir     outputs/exp1/concept_dataset
# Outputs:
#   outputs/exp1/concept_dataset/{train,val,test}/concept_probs.pt
#   outputs/exp1/concept_dataset/{train,val,test}/concept_logits.pt
#   outputs/exp1/concept_dataset/{train,val,test}/class_labels.pt
#   outputs/exp1/concept_dataset/{train,val,test}/gt_concepts.pt
#   outputs/exp1/concept_dataset/summary.json  ← concept accuracy per split

# Evaluate: concept acc, GT acc, pred acc, gap
python src/eval_sequential.py \
    --stage1_ckpt outputs/exp1/seed_1_linear/stage1/best_model_1.pth \
    --linear_ckpt outputs/exp1/seed_1_linear/stage2_linear/best_model_1.pth \
    --out_dir outputs/exp1/eval
```

---

## Experiment 2: Scale Comparison

Train a small and large variant of both the linear and ANFIS label predictors to justify model size choices and ensure comparisons are fair at matched capacity.

**Small**:
- Linear: 112 → 200 (standard CBM linear layer, ~22K params)
- ANFIS: k=1 rule per class, 112 unshared MFs per rule

**Large**:
- Linear: 112 → 512 → 200 MLP (roughly matched to large ANFIS param count)
- ANFIS: k=4 rules per class, 112 unshared MFs per rule

**Training setting**: Sequential for all variants — concept predictor frozen, label predictor trained on predicted concepts  
**All other hyperparameters**: identical to Experiment 1

**Metrics**: Accuracy gap (GT concepts acc − pred concepts acc) for each variant. The goal is to show ANFIS improves over its linear counterpart at both scales, and that the large ANFIS gains come from interpretable structure rather than raw capacity.

### Commands

Stage 1 is identical across all variants — reuse the checkpoint from Experiment 1.

```bash
# ── Small ANFIS (k=1) — seeds 1, 2, 3 ────────────────────────────────────
for SEED in 1 2 3; do
  python src/train_sequential.py \
      --classifier anfis --num_rules 1 --seed $SEED \
      --skip_stage1 \
      --stage1_ckpt outputs/exp1/seed_1_linear/stage1/best_model_1.pth \
      --log_dir outputs/exp2
  # → outputs/exp2/seed_${SEED}_anfis_r1/stage2_anfis_r1/best_model_${SEED}.pth
done

# ── Large ANFIS (k=4) — seeds 1, 2, 3 ────────────────────────────────────
for SEED in 1 2 3; do
  python src/train_sequential.py \
      --classifier anfis --num_rules 4 --seed $SEED \
      --skip_stage1 \
      --stage1_ckpt outputs/exp1/seed_1_linear/stage1/best_model_1.pth \
      --log_dir outputs/exp2
  # → outputs/exp2/seed_${SEED}_anfis_r4/stage2_anfis_r4/best_model_${SEED}.pth
done

# ── Small linear — seeds 2, 3 (seed 1 already done in Exp 1) ─────────────
for SEED in 2 3; do
  python src/train_sequential.py \
      --classifier linear --seed $SEED \
      --skip_stage1 \
      --stage1_ckpt outputs/exp1/seed_1_linear/stage1/best_model_1.pth \
      --log_dir outputs/exp2
  # → outputs/exp2/seed_${SEED}_linear/stage2_linear/best_model_${SEED}.pth
done

# ── Large linear (112→512→200 MLP) — seeds 1, 2, 3 ───────────────────────
for SEED in 1 2 3; do
  python src/train_sequential.py \
      --classifier linear --hidden_dim 512 --seed $SEED \
      --skip_stage1 \
      --stage1_ckpt outputs/exp1/seed_1_linear/stage1/best_model_1.pth \
      --log_dir outputs/exp2
  # → outputs/exp2/seed_${SEED}_linear_h512/stage2_linear_h512/best_model_${SEED}.pth
done

# ── Evaluate all variants (run once per seed) ─────────────────────────────
for SEED in 1 2 3; do
  # Small linear vs small ANFIS (k=1)
  python src/eval_sequential.py \
      --stage1_ckpt outputs/exp1/seed_1_linear/stage1/best_model_1.pth \
      --linear_ckpt outputs/exp2/seed_${SEED}_linear/stage2_linear/best_model_${SEED}.pth \
      --anfis_ckpt  outputs/exp2/seed_${SEED}_anfis_r1/stage2_anfis_r1/best_model_${SEED}.pth \
      --num_rules 1 \
      --out_dir outputs/exp2/eval_r1_seed_${SEED}

  # Large linear vs large ANFIS (k=4)
  python src/eval_sequential.py \
      --stage1_ckpt outputs/exp1/seed_1_linear/stage1/best_model_1.pth \
      --linear_ckpt outputs/exp2/seed_${SEED}_linear_h512/stage2_linear_h512/best_model_${SEED}.pth \
      --linear_hidden_dim 512 \
      --anfis_ckpt  outputs/exp2/seed_${SEED}_anfis_r4/stage2_anfis_r4/best_model_${SEED}.pth \
      --num_rules 4 \
      --out_dir outputs/exp2/eval_r4_seed_${SEED}
done
```

---

## Experiment 3: Main Results

Using the best ANFIS configuration from Experiment 2, compare linear and ANFIS label predictors in the sequential setting at both scales. No new training — pull results from Experiment 2 checkpoints.

Concept accuracy (Stage 1, shared across all rows): **96.93%**

| Scale | Model          | Seed | GT Concepts Acc | Pred Concepts Acc | Gap     |
|-------|----------------|------|-----------------|-------------------|---------|
| Small | Linear         | 1    | 99.48%          | 76.80%            | −22.68pp |
| Small | Linear         | 2    | 99.48%          | 76.63%            | −22.85pp |
| Small | Linear         | 3    | 98.96%          | 76.73%            | −22.23pp |
| Small | ANFIS (k=1)    | 1    | 98.07%          | 76.08%            | −21.99pp |
| Small | ANFIS (k=1)    | 2    | 100.00%         | 76.58%            | −23.42pp |
| Small | ANFIS (k=1)    | 3    | 98.45%          | 76.48%            | −21.97pp |
| Large | Linear (h=512) | 1    | 100.00%         | 76.42%            | −23.58pp |
| Large | Linear (h=512) | 2    | 100.00%         | 76.72%            | −23.28pp |
| Large | Linear (h=512) | 3    | 100.00%         | 76.68%            | −23.32pp |
| Large | ANFIS (k=4)    | 1    | 100.00%         | 76.46%            | −23.54pp |
| Large | ANFIS (k=4)    | 2    | 100.00%         | 76.41%            | −23.59pp |
| Large | ANFIS (k=4)    | 3    | 100.00%         | 76.61%            | −23.39pp |


---

## Experiment 4: Intervention Protocol

How much does accuracy improve when a user corrects concept errors? This is the central human-centric experiment.

### Concept Group Structure

The 112 concepts are organised into 27 mutually exclusive groups (group 23 from the original 28 has no surviving members after the 112-concept filter). Within each group the concepts are one-hot: exactly one concept in the group is 1 per instance by construction (e.g. all bill-colour options form one group — a bird has exactly one bill colour). Group sizes range from 1 to 7 concepts.

Intervening on a group means setting **all** concepts in that group to their GT binary values simultaneously. This is the natural unit of human correction: a user who identifies the bill colour fixes the entire bill-colour group in one step, not one attribute at a time. It also respects the one-hot constraint — correcting individual concepts independently could produce invalid combinations (e.g. two bill colours both set to 1).

**Group map (0-indexed positions in the 112-vector)**:

| Group | # concepts | Positions |
|-------|-----------|-----------|
| 1  | 4 | 0–3 |
| 2  | 6 | 4–9 |
| 3  | 6 | 10–15 |
| 4  | 7 | 16–22 |
| 5  | 2 | 23–24 |
| 6  | 6 | 25–30 |
| 7  | 1 | 31 |
| 8  | 5 | 32–36 |
| 9  | 2 | 37–38 |
| 10 | 6 | 39–44 |
| 11 | 5 | 45–49 |
| 12 | 2 | 50–51 |
| 13 | 2 | 52–53 |
| 14 | 5 | 54–58 |
| 15 | 5 | 59–63 |
| 16 | 6 | 64–69 |
| 17 | 7 | 70–76 |
| 18 | 1 | 77 |
| 19 | 3 | 78–80 |
| 20 | 3 | 81–83 |
| 21 | 3 | 84–86 |
| 22 | 3 | 87–89 |
| 24 | 6 | 90–95 |
| 25 | 3 | 96–98 |
| 26 | 4 | 99–102 |
| 27 | 6 | 103–108 |
| 28 | 3 | 109–111 |

### Setup

On the test set, for each instance identify which concept groups are incorrectly predicted. A group is **wrong** if any concept within it differs from its GT value (i.e. the predicted argmax within the group does not match the GT one-hot). Sweep the fraction of wrong groups corrected from 0% to 100% in 10% increments, selecting which groups to correct randomly. Repeat each sweep 5 times with different random seeds and report mean ± std.

The 2 singleton groups (groups 7 and 18, positions 31 and 77) are included in the sweep as normal — they can still be wrong or right.

### Intervention Types

**Hard intervention** (linear and ANFIS): set all concepts in the intervened group to their GT binary values (one concept becomes 1, the rest 0).

**Graded intervention** (ANFIS only): map GT binary values to soft confidence scores — annotated 1 → 0.7, annotated 0 → 0.3 — applied across all concepts in the group simultaneously. This represents a user expressing high but not certain confidence, which is realistic in practice.

### Output

- Accuracy vs. fraction of groups intervened (0%–100%), one curve per model and intervention type
- Intervention efficiency: number of group corrections required to reach 80%, 85%, 90% accuracy for each model
- Compare against the original per-concept intervention curve (from the CBM paper) to show whether group-level intervention is more or less efficient per user action

### Commands

Uses the best ANFIS checkpoint from Experiment 3. Replace `NUM_RULES` accordingly.

```bash
NUM_RULES=<best_from_exp2>

# ── Group-based TTI curve (hard + graded intervention) ───────────────────
python src/eval_tti.py \
    --stage1_ckpt outputs/exp1/seed_1_linear/stage1/best_model_1.pth \
    --linear_ckpt outputs/exp2/seed_1_linear/stage2_linear/best_model_1.pth \
    --anfis_ckpt  outputs/exp2/seed_1_anfis_r${NUM_RULES}/stage2_anfis_r${NUM_RULES}/best_model_1.pth \
    --num_rules   $NUM_RULES \
    --concept_source predicted \
    --groups_json data/concept_groups_28.json \
    --trials 5 \
    --out_dir outputs/exp4/tti_groups

# ── Confidence / graded-only eval ────────────────────────────────────────
python src/eval_confidence.py \
    --stage1_ckpt outputs/exp1/seed_1_linear/stage1/best_model_1.pth \
    --linear_ckpt outputs/exp2/seed_1_linear/stage2_linear/best_model_1.pth \
    --anfis_ckpt  outputs/exp2/seed_1_anfis_r${NUM_RULES}/stage2_anfis_r${NUM_RULES}/best_model_1.pth \
    --num_rules   $NUM_RULES \
    --out_dir outputs/exp4/confidence

# ── Targeted vs random intervention (sanity check) ───────────────────────
python src/eval_targeted_tti.py \
    --stage1_ckpt outputs/exp1/seed_1_linear/stage1/best_model_1.pth \
    --linear_ckpt outputs/exp2/seed_1_linear/stage2_linear/best_model_1.pth \
    --anfis_ckpt  outputs/exp2/seed_1_anfis_r${NUM_RULES}/stage2_anfis_r${NUM_RULES}/best_model_1.pth \
    --num_rules   $NUM_RULES \
    --groups_json data/concept_groups_28.json \
    --trials 5 \
    --out_dir outputs/exp4/targeted_tti
```

---

## Later On

### Experiment 5: Membership Function Analysis

Per-concept difficulty vs. learned MF variance (σ). Hypothesis: harder-to-predict concepts develop wider MFs, meaning ANFIS implicitly encodes concept uncertainty in its structure. Correlate per-concept prediction accuracy with mean learned σ across rules and classes. Visualize MF shapes for the 5 hardest and 5 easiest concepts.

### Experiment 6: Rule Interpretability Analysis

Global and local rule analysis addressing the audience and scale lenses from Pickering et al.

- **Global**: for each class, identify top-3 rules by firing strength on correctly classified test instances. Extract top-5 concepts per rule by consequent weight. Convert to natural language and compare with linear model's top-5 weighted concepts for the same class.
- **Local**: select 10 test instances (5 where ANFIS and linear agree, 5 where they disagree). Show firing strengths per rule, most activated concepts, and final prediction for each.
- **Disagreement analysis**: characterize whether ANFIS/linear disagreements cluster around instances with higher concept prediction uncertainty.
