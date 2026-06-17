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

## Experiment 5: Instance-Level Concepts with Visibility (Soft vs Hard)

Experiments 1–4 train the concept predictor on **class-level** concept labels:
each attribute is the majority vote over all images of a species, so every bird
of a class shares one identical 112-d concept vector. This experiment instead
trains Stage 1 on **instance-level** concepts derived from the per-image CUB
annotations (`image_attribute_labels_clean.txt`), which record, for every
(image, attribute), an `is_present` flag and a `certainty_id`
(1 = not visible, 2 = guessing, 3 = probably, 4 = definitely). The same canonical
112 attributes as Exp 1–4 are used — only the label *values* change.

**Question**: does training on per-image concept supervision, and softening
targets by annotator certainty, change concept accuracy and the downstream
label-accuracy gap relative to the class-level baseline?

### Label Regimes

All regimes use the identical canonical 112-attribute columns (recovered/verified
by `src/build_instance_labels.py`).

- **Hard** — binary per-image label: concept = 1 iff present **and** visible
  (`is_present==1 and certainty>=2`); not-visible (certainty 1) → 0.
- **Soft** — certainty-graded confidence target in [0, 1]:
  definitely → 0.95, probably → 0.85, guessing → 0.65; not-visible / absent → 0.
  Thresholding Soft at 0.5 recovers Hard exactly. BCE-with-logits trains directly
  on these soft targets (no loss change).
- **Class-level (baseline)** — the original Exp 1/3 Stage-1 model.

**Visibility**: not-visible attributes are treated as absent (→ 0), matching how
the class-level labels were constructed.

### Setup

- **Stage 1**: retrain InceptionV3 end-to-end on Hard and on Soft instance targets
  (seed 1). All other hyperparameters identical to Experiment 1.
- **Stage 2**: train both a **linear** and an **ANFIS (k=4)** label predictor
  (sequential, on each Stage-1 model's predicted concepts), seed 1.
- **Evaluation**: concept accuracy is always scored against the **instance_hard**
  ground truth (the binary per-image truth) for every regime, so the three
  Stage-1 models are compared on identical targets. Label accuracy is reported on
  GT concepts and on predicted concepts, with the GT − pred gap.

### Metrics

- Concept accuracy (vs instance_hard GT) for Hard / Soft / class-level Stage-1.
- Label accuracy with GT concepts, with predicted concepts, and the gap — for the
  linear and ANFIS heads under each regime.
- Comparison table: does instance-level (and soft) supervision narrow the gap?

### Commands

```bash
# ── One-time: build instance-level labels on the canonical 112 columns ───────
python src/build_instance_labels.py
#   → data/instance_concepts/instance_labels.pt        (hard + soft, per image)
#   → data/instance_concepts/selected_attr_ids.json    (112 attribute ids + names)

# ── Full pipeline (Stage-1 retrain ×2, Stage-2 linear+ANFIS, cache, eval) ────
./exp5.sh
#   REGIMES="hard" ./exp5.sh   # to run a single regime
```

`exp5.sh` runs, for each regime ∈ {hard, soft}:

```bash
REGIME=hard            # or soft
SRC=instance_${REGIME}
LOG=outputs/exp5/${REGIME}
STAGE1=${LOG}/seed_1_linear/stage1/best_model_1.pth

# Stage 1 (X→C on instance labels) + Stage 2 linear (C→Y)
python src/train_sequential.py \
    --concept_label_source $SRC --classifier linear --seed 1 --log_dir $LOG

# Stage 2 ANFIS (k=4), reusing the Stage-1 just trained
python src/train_sequential.py \
    --classifier anfis --num_rules 4 --seed 1 \
    --skip_stage1 --stage1_ckpt $STAGE1 --log_dir $LOG

# Cache predicted concepts (GT = instance_hard)
python src/make_concept_dataset.py \
    --stage1_ckpt $STAGE1 --concept_label_source instance_hard \
    --out_dir ${LOG}/concept_dataset

# Evaluate concept acc / GT acc / pred acc / gap (scored vs instance_hard)
python src/eval_sequential.py \
    --stage1_ckpt $STAGE1 \
    --linear_ckpt ${LOG}/seed_1_linear/stage2_linear/best_model_1.pth \
    --anfis_ckpt  ${LOG}/seed_1_anfis_r4/stage2_anfis_r4/best_model_1.pth \
    --num_rules 4 --concept_label_source instance_hard \
    --out_dir ${LOG}/eval
```

The class-level baseline (Exp 1/3 checkpoints) is re-evaluated against the same
`instance_hard` GT for an apples-to-apples concept-accuracy comparison.

---

## Experiment 6: Frozen-Backbone Instance-Level CBM

Results from Experiment 5 currently show that the models are having better results with the predicted concepts rather than the ground truth concepts which results in some concerns.

1. If ground truths are worse, this undermines all testing on interventions since the label predictor cant use the ground truths well. 
2. What is the label predictor learning if it does better on predicted concepts: is this a symptom of concept leakage?
3. Since the big difference between experiment 5 and previous ones is we are training on instance level data instead which is much noisier, is there any way we can handle the extra noise better


To accomodate for 2 and 3, we are freezing the backbone of the Inception to prevent leakage.

### Setup

Stage 1 is a **linear probe**: the ImageNet-pretrained InceptionV3 backbone is frozen and only the concept head is trained, on instance-level targets (`instance_hard` / `instance_soft`). On top of that single frozen Stage-1 we train all three **large** Stage-2 heads — linear (112→512→200), ANFIS (k=4), DCNFIS (k=4) — and evaluate them together. Seed 1; predicted- and GT-concept label accuracy are scored against the instance GT of the matching regime.

### Results

Stage-1 concept accuracy (frozen backbone, vs instance GT): **hard 81.48%**, **soft 81.20%**.

| Regime | Head           | Pred Concepts Acc | GT Concepts Acc | Gap (pred − GT) |
|--------|----------------|-------------------|-----------------|-----------------|
| Hard   | Linear (h=512) | 43.17%            | 24.72%          | +18.45pp        |
| Hard   | ANFIS (k=4)    | 37.80%            | 20.83%          | +16.97pp        |
| Hard   | DCNFIS (k=4)   | 45.25%            | 18.83%          | +26.42pp        |
| Soft   | Linear (h=512) | 41.56%            | 23.97%          | +17.59pp        |
| Soft   | ANFIS (k=4)    | 36.30%            | 19.59%          | +16.71pp        |
| Soft   | DCNFIS (k=4)   | 44.91%            | 18.47%          | +26.44pp        |

On predicted concepts, **DCNFIS is best, then linear, then ANFIS** in both regimes. But the **inversion from Exp 5 persists even with the backbone frozen**: every head scores higher on predicted concepts than on GT concepts (positive gap), and DCNFIS shows the largest gap (~+26pp). Freezing the backbone therefore does not remove the leakage — the heads are exploiting structure in the predicted concept vectors that the clean GT vectors lack.

### Commands

```bash
# one-time: build instance-level labels
python src/build_instance_labels.py

# frozen Stage-1 linear probe + large linear/ANFIS/DCNFIS heads + eval, both regimes
bash exp6.sh
#   overrides: SEED=1 NUM_RULES=4 HIDDEN=512 REGIMES="hard soft"
# → outputs/exp6/<regime>/eval/sequential_eval.json
```


## Experiment 7: Concept Ceiling on GT Instance Concepts

Since our intereventions are worse, the next question is what is the upper bound of our label predictors off of instance level data. Experiment 7 tackles this by training all the models (ANFIS,DCNFIS, Linear) off of the ground truth labels for both instance_hard (binary concepts) and instance_soft(soft concepts)


This is the *independent* CBM setting (C→Y on GT concepts), but on instance labels rather than class-level majority votes, and with no Stage-1 backbone — the heads see the human instance concepts directly. It measures the **concept ceiling**: given perfect instance concepts, how separable are the 200 CUB classes? Seed 1, k=4 rules; best checkpoint selected on val, accuracy reported on test.

### Results

| Regime | Head             | Params | Val Acc | Test Acc |
|--------|------------------|--------|---------|----------|
| Hard   | Linear (112→200) | 22.6K  | 40.23%  | 39.75%   |
| Hard   | Linear (h=512)   | 160.5K | 42.82%  | 41.34%   |
| Hard   | ANFIS (k=4)      | 269.6K | 37.48%  | 36.59%   |
| Hard   | DCNFIS (k=4)     | 269.6K | 32.89%  | 33.09%   |
| Soft   | Linear (112→200) | 22.6K  | 40.90%  | 40.27%   |
| Soft   | Linear (h=512)   | 160.5K | 42.65%  | 41.11%   |
| Soft   | ANFIS (k=4)      | 269.6K | 38.31%  | 38.04%   |
| Soft   | DCNFIS (k=4)     | 269.6K | 33.47%  | 33.60%   |

Even with **perfect** instance concepts the ceiling tops out at **~41%** (large linear), versus the near-100% GT-concept accuracy on class-level concepts in Exp 3. Our results show the models are having trouble compressing the instance-level data, which appears to be a fundamental limitation of this approach (handled by a class vector in the original CBM paper and acknowledged by the authors in the appendix). Note the ordering also flips relative to Exp 6: on clean GT concepts **linear wins and DCNFIS is worst** — the reverse of the predicted-concept ranking — suggesting DCNFIS's Exp 6 edge came from exploiting the predicted (leaky) concepts rather than from better class separation.

### Commands

```bash
bash exp7.sh
#   overrides: SEED=1 NUM_RULES=4 REGIMES="hard soft" HEADS="linear anfis dcnfis"
# → outputs/experiment_7/summary.json
```


## Experiment 8

One of the papers I read (Mixture of Experts Concept Bottlneck Models) attempted to use binary conjunctive rules and noticed that for datasets with more than 100 concepts, they had worse error rates. They attributed this "to the rigid nature of purely conjunctive rules: when predictions rely on formulas like c1 ∧ . . . ∧ ck, a single mispredicted concept invalidates the entire rule. This failure mode becomes increasingly critical as K grows". Our rules are conjunctive which as shown before in experiment5 has issues with being dependent on the inputs and firing appropriately (i attempted to handle this with the dcnfis structure).

Experiment 8 attempts to test this theory out (is the number of concepts restricting how our models learns) by training the C→Y heads on a 22-concept interpretable subset (7 attribute groups) of the class-level concept vectors — the binary `attribute_label` (112-d) stored in the `class_attr_data_10` pkls — with no Stage-1 backbone, mirroring Experiment 7's full-112 ceiling probe.



