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

---

## Experiment 9: Sequential Pipeline & Interventions on the 22-Concept Bottleneck

Experiment 8 measured the **independent** ceiling of the 22-concept bottleneck (heads trained directly on GT concepts, no backbone — the Exp 7 analog). Experiment 9 closes the loop by re-running the full **sequential** X→C→Y pipeline and the human-intervention protocol on that same 22-concept subset — i.e. **Experiments 1–4 redone with 22 concepts instead of 112**.

The point is to test the Mixture-of-Experts-CBM hypothesis from Exp 8 in the realistic predicted-concept + intervention setting rather than only at the GT ceiling: does shrinking the conjunctive bottleneck from 112 → 22 concepts narrow the GT − pred gap (Exp 3) and make group interventions more efficient per user action (Exp 4)? The relationship is exactly Exp 8 : Exp 9 :: Exp 7 : Exp 1–4 — same concept subset, GT/independent vs predicted/sequential.

The 22 concepts are the identical 7 interpretable attribute groups as Experiment 8 (`CONCEPT_GROUPS` in `src/train_cy_subset.py`), given as 0-indexed columns into the 112-vector:

```
has_bill_shape    0,1,2,3        has_head_pattern  37,38
has_breast_color  39,40,41,42,43,44   has_bill_length  51,52
has_wing_shape    76,77          has_tail_pattern  86,87,88
has_bill_color    99,100,101                      -> 22 concepts
```

**Concept predictor (Stage 1)**: **retrain** InceptionV3 end-to-end with a **22-output concept head** on the GT concepts sliced to the 22 columns above (seed 1), all other Stage-1 hyperparameters identical to Experiment 1. We deliberately do **not** reuse Exp 1's 112-concept backbone and slice it at inference: that backbone was optimised to predict all 112 attributes jointly, so its 22 surviving logits are still shaped by the other 90 concepts (a leakage path that would make the bottleneck only nominally 22-wide). Retraining a dedicated 22-concept predictor makes the bottleneck genuinely 22-wide end-to-end and keeps the X→C→Y story clean. Concept accuracy is then measured directly over the 22 outputs.

**Implementation note**: a `--concept_indices` flag is threaded through the *whole* sequential pipeline (shared parser `parse_concept_indices` in `src/data.py`; empty = all 112, so existing Exp 1–8 commands are unchanged). It controls every stage at once — Stage 1 builds its `ConceptPredictor` with `len(subset)` outputs and trains on the GT concepts sliced to those columns; Stage-2 training (`train_sequential.py`), the cached-concept builder (`make_concept_dataset.py`), and the evaluator (`eval_sequential.py`) all operate on the resulting 22-d vectors. `train_sequential.py` also writes a `result.json` (Exp-8 schema, with `concept_indices`) into each `stage2_<tag>/` dir so `tti_cy_subset.py` can rebuild the head; that script auto-detects a native-22-output Stage-1 and skips the legacy 112→subset slice. The 22-column string used throughout is:

```bash
SUBSET="0,1,2,3,37,38,39,40,41,42,43,44,51,52,76,77,86,87,88,99,100,101"
```

**Run everything** in two scripts — `exp9.sh` does training + eval (9.1–9.3); `tti_exp9.sh` does the interventions and plots (9.4):

```bash
bash exp9.sh        # 9.1-9.3: Stage-1 retrain, all 6 heads ×3 seeds, cache, eval
#   overrides: SEEDS="1 2 3" RULES_SMALL=1 RULES_LARGE=4 HIDDEN=512

bash tti_exp9.sh    # 9.4: group TTI per policy ×head ×seed, then plot_tti overlays
#   overrides: POLICIES, SEEDS, RULES_SMALL, RULES_LARGE, HIDDEN, N_TRIALS, SKIP_PLOT=1
```

The per-step commands below are what these scripts run.

### 9.1 — Replication baseline (= Exp 1, 22 concepts)

Retrain Stage 1 (X→C) with a 22-concept head, then train a linear label predictor sequentially on its 22-d predicted concepts.

**Metrics**: concept accuracy (over the 22 subset concepts), label accuracy with GT concepts, label accuracy with predicted concepts, gap (GT − pred).

```bash
SUBSET="0,1,2,3,37,38,39,40,41,42,43,44,51,52,76,77,86,87,88,99,100,101"

# Stage 1 (X→C, 22-output InceptionV3) + Stage 2 (C→Y, linear), both on 22 concepts
python src/train_sequential.py \
    --classifier linear --seed 1 \
    --concept_indices "$SUBSET" \
    --log_dir outputs/exp9
# Checkpoints:
#   Stage 1 → outputs/exp9/seed_1_linear/stage1/best_model_1.pth   (22 outputs)
#   Stage 2 → outputs/exp9/seed_1_linear/stage2_linear/best_model_1.pth
STAGE1=outputs/exp9/seed_1_linear/stage1/best_model_1.pth

# Cache predicted 22-d concept vectors for all splits (reused below)
python src/make_concept_dataset.py \
    --stage1_ckpt $STAGE1 \
    --concept_indices "$SUBSET" \
    --out_dir outputs/exp9/concept_dataset

# Evaluate: concept acc (22 cols), GT acc, pred acc, gap
python src/eval_sequential.py \
    --stage1_ckpt $STAGE1 \
    --linear_ckpt outputs/exp9/seed_1_linear/stage2_linear/best_model_1.pth \
    --concept_indices "$SUBSET" \
    --out_dir outputs/exp9/eval
```

### 9.2 — Scale comparison (= Exp 2, 22 concepts)

Small and large variants of linear, ANFIS, and DCNFIS, all sequential on the 22-d predicted concepts. Stage 1 is shared — the retrained 22-concept backbone from 9.1 (`--skip_stage1`). DCNFIS is included here (unlike Exp 1–4) so 9.4 can overlay all three head families, mirroring Exp 8.

- **Small** — Linear: 22 → 200 (`--hidden_dim 0`); ANFIS / DCNFIS: k=1 rule per class.
- **Large** — Linear: 22 → 512 → 200 MLP; ANFIS / DCNFIS: k=4 rules per class.

```bash
SUBSET="0,1,2,3,37,38,39,40,41,42,43,44,51,52,76,77,86,87,88,99,100,101"
STAGE1=outputs/exp9/seed_1_linear/stage1/best_model_1.pth   # 22-output backbone from 9.1

for SEED in 1 2 3; do
  for K in 1 4; do                       # k=1 (small) and k=4 (large) fuzzy heads
    python src/train_sequential.py --classifier anfis  --num_rules $K --seed $SEED \
        --skip_stage1 --stage1_ckpt $STAGE1 --concept_indices "$SUBSET" --log_dir outputs/exp9
    python src/train_sequential.py --classifier dcnfis --num_rules $K --seed $SEED \
        --skip_stage1 --stage1_ckpt $STAGE1 --concept_indices "$SUBSET" --log_dir outputs/exp9
  done
  # Small linear (seed 1 already done in 9.1)
  [ "$SEED" != "1" ] && python src/train_sequential.py --classifier linear --seed $SEED \
      --skip_stage1 --stage1_ckpt $STAGE1 --concept_indices "$SUBSET" --log_dir outputs/exp9
  # Large linear (22→512→200)
  python src/train_sequential.py --classifier linear --hidden_dim 512 --seed $SEED \
      --skip_stage1 --stage1_ckpt $STAGE1 --concept_indices "$SUBSET" --log_dir outputs/exp9
done

# Evaluate all variants (per seed) — small trio then large trio
for SEED in 1 2 3; do
  python src/eval_sequential.py --stage1_ckpt $STAGE1 --concept_indices "$SUBSET" \
      --linear_ckpt outputs/exp9/seed_${SEED}_linear/stage2_linear/best_model_${SEED}.pth \
      --anfis_ckpt  outputs/exp9/seed_${SEED}_anfis_r1/stage2_anfis_r1/best_model_${SEED}.pth \
      --num_rules 1 \
      --dcnfis_ckpt outputs/exp9/seed_${SEED}_dcnfis_r1/stage2_dcnfis_r1/best_model_${SEED}.pth \
      --dcnfis_num_rules 1 --out_dir outputs/exp9/eval_r1_seed_${SEED}

  python src/eval_sequential.py --stage1_ckpt $STAGE1 --concept_indices "$SUBSET" \
      --linear_ckpt outputs/exp9/seed_${SEED}_linear_h512/stage2_linear_h512/best_model_${SEED}.pth \
      --linear_hidden_dim 512 \
      --anfis_ckpt  outputs/exp9/seed_${SEED}_anfis_r4/stage2_anfis_r4/best_model_${SEED}.pth \
      --num_rules 4 \
      --dcnfis_ckpt outputs/exp9/seed_${SEED}_dcnfis_r4/stage2_dcnfis_r4/best_model_${SEED}.pth \
      --dcnfis_num_rules 4 --out_dir outputs/exp9/eval_r4_seed_${SEED}
done
```

### 9.3 — Main results (= Exp 3, 22 concepts)

No new training — pull from the 9.2 checkpoints. Same table shape as Exp 3, plus a row comparing against the full-112 sequential numbers (Exp 3) and the 22-concept GT ceiling (Exp 8) so the effect of the bottleneck and of predicted-vs-GT concepts is visible in one place.

Stage-1 concept accuracy over the 22 subset columns (test, shared across all rows): **96.48%** (train 99.95%, val 99.97%).

Gap is reported as GT − pred (positive = headroom recovered by fixing concepts), matching the `gap_pp` field written by `eval_sequential.py`.

| Scale | Model          | Seed | GT Concepts Acc | Pred Concepts Acc | Gap     |
|-------|----------------|------|-----------------|-------------------|---------|
| Small | Linear         | 1    | 87.69%          | 66.02%            | +21.68pp |
| Small | Linear         | 2    | 87.69%          | 66.21%            | +21.49pp |
| Small | Linear         | 3    | 87.69%          | 66.24%            | +21.45pp |
| Small | ANFIS (k=1)    | 1    | 86.64%          | 64.89%            | +21.75pp |
| Small | ANFIS (k=1)    | 2    | 86.66%          | 64.70%            | +21.95pp |
| Small | ANFIS (k=1)    | 3    | 85.69%          | 64.45%            | +21.25pp |
| Small | DCNFIS (k=1)   | 1    | 87.69%          | 65.31%            | +22.39pp |
| Small | DCNFIS (k=1)   | 2    | 87.63%          | 65.48%            | +22.14pp |
| Small | DCNFIS (k=1)   | 3    | 87.64%          | 65.59%            | +22.06pp |
| Large | Linear (h=512) | 1    | 87.64%          | 66.48%            | +21.16pp |
| Large | Linear (h=512) | 2    | 87.68%          | 65.95%            | +21.73pp |
| Large | Linear (h=512) | 3    | 87.69%          | 66.28%            | +21.42pp |
| Large | ANFIS (k=4)    | 1    | 87.69%          | 65.69%            | +22.01pp |
| Large | ANFIS (k=4)    | 2    | 87.66%          | 65.76%            | +21.90pp |
| Large | ANFIS (k=4)    | 3    | 87.66%          | 65.45%            | +22.21pp |
| Large | DCNFIS (k=4)   | 1    | 87.71%          | 65.67%            | +22.04pp |
| Large | DCNFIS (k=4)   | 2    | 87.61%          | 64.52%            | +23.09pp |
| Large | DCNFIS (k=4)   | 3    | 87.69%          | 65.22%            | +22.47pp |

**Takeaway**: shrinking the conjunctive bottleneck 112 → 22 does **not** close the GT − pred gap — it stays ~21–23pp, essentially unchanged from full-112 Exp 3 (~22–24pp), so the Mixture-of-Experts-CBM "too many concepts" hypothesis (Exp 8) does not explain the sequential gap. The 22-concept GT ceiling is now only ~85–88% (vs near-100% on class-level concepts in Exp 3) because each instance no longer shares one class concept vector, and predicted-concept accuracy lands ~64–66% across all heads. Linear ≈ DCNFIS > ANFIS on predicted concepts, with all three within ~1.5pp; no head family meaningfully separates at this bottleneck width.

### 9.4 — Intervention protocol (= Exp 4, 22 concepts)

The 22 concepts form **7 mutually exclusive groups** (the attribute groups above). Each group is one-hot per instance, so intervening means setting **all** concepts in a group to their GT binary values at once — the same group-as-unit-of-correction logic as Exp 4, but with 7 groups instead of 27 and no singleton groups (every group has ≥ 2 concepts).

**Group map (positions within the 22-d subset vector, with the original 112-column positions for traceability)**:

| Group | Name             | # concepts | Subset positions | Orig 112 positions |
|-------|------------------|-----------|------------------|--------------------|
| 1 | has_bill_shape    | 4 | 0–3   | 0,1,2,3 |
| 2 | has_head_pattern  | 2 | 4–5   | 37,38 |
| 3 | has_breast_color  | 6 | 6–11  | 39–44 |
| 4 | has_bill_length   | 2 | 12–13 | 51,52 |
| 5 | has_wing_shape    | 2 | 14–15 | 76,77 |
| 6 | has_tail_pattern  | 3 | 16–18 | 86,87,88 |
| 7 | has_bill_color    | 3 | 19–21 | 99,100,101 |

**Setup**: on the test set, sweep the fraction of *wrong* groups corrected from 0% to 100% (a group is wrong if its predicted argmax ≠ the GT one-hot), choosing which groups to correct at random, 5 trials × different seeds, report mean ± std. With only 7 groups the sweep is naturally indexed by the number of revealed groups n = 0…7 (= `n_replace` in `tti_cy_subset.py`): n=0 is the genuine predicted-concept accuracy, n=7 is the 22-concept GT ceiling.

**What the sweep does**: the predicted→GT group reveal — at each step the chosen groups are revealed (to GT, subject to the visibility policy below), `n_trials` random group orderings per step, max over trials (the Exp 4 metric). The n=0 starting vector comes **straight from the Exp 9 22-output Stage-1** (no column slicing — the backbone already outputs exactly the 22 concepts; `tti_cy_subset.py` auto-detects this), and the heads are the Exp 9 predicted-trained ones (not Exp 8's GT-trained heads).

**Visibility policies** (per-image annotator certainty): each record's 312-long `attribute_certainty` (1 = not visible … 4 = definitely) is sliced to the 22 concepts via `selected_attr_ids.json` (the 112→312 column map; `attribute_id = value + 1`), giving genuine per-image visibility. The same three policies as full-112 Exp 4 apply:
- **abstain** — never reveal not-visible concepts (certainty == 1); they keep the model's prediction (paper method).
- **zero** — reveal not-visible concepts as 0 (repo behavior).
- **oracle** — ignore visibility, reveal GT (optimistic bound; identical to the original subset sweep, the default).

(The **graded** ANFIS soft-confidence variant is still not part of the subset sweep — that would need extending `tti_cy_subset.py`.)

**Output**: `tti_exp9.sh` runs `tti_cy_subset.py` once per policy × head × seed into `plot_tti`'s policy-namespaced layout (`outputs/exp9/tti/<policy>/<run_prefix>_seed<seed>/`), then `plot_tti.py` produces — per policy — the small & large overlays (Linear / ANFIS / DCNFIS) per seed and seed-averaged, plus a cross-policy `policy_comparison.png`. The run-folder names must match `plot_tti.py`'s `PAIRS` exactly (`small_linear`, `small_anfis_r1`, `small_dcnfis_r1`, `large_linear_h512`, `large_anfis_r4`, `large_dcnfis_r4`).

```bash
# whole of 9.4 in one go (3 policies × 6 heads × seeds → curves → overlays + policy plot)
bash tti_exp9.sh
#   overrides: POLICIES="abstain zero oracle" SEEDS="1 2 3" N_TRIALS=5

# …under the hood, per policy × head × seed (run_dir = the stage2_<tag>/ folder):
STAGE1=outputs/exp9/seed_1_linear/stage1/best_model_1.pth   # 22-output backbone from 9.1
python src/tti_cy_subset.py \
    --run_dirs outputs/exp9/seed_1_dcnfis_r1/stage2_dcnfis_r1 \
    --stage1_ckpt $STAGE1 --n_trials 5 --invisible_policy abstain \
    --out_dir outputs/exp9/tti/abstain/small_dcnfis_r1_seed1   # name matches plot_tti's PAIRS

# …then per-policy overlays + cross-policy comparison:
python src/plot_tti.py --tti_dir outputs/exp9/tti --out_dir outputs/exp9/plots
```

### 9.4 Results

Group-reveal curves, seed-averaged (mean over seeds 1–3 of the per-step max-over-trials accuracy). `n` = number of the 7 groups revealed: `n=0` is the genuine predicted-concept accuracy, `n=7` is the 22-concept GT ceiling. Std across seeds is small (≤0.5pp) except where noted.

**Oracle** (ignore visibility — optimistic upper bound, the default):

| Head              | n=0   | n=1   | n=2   | n=3   | n=4   | n=5   | n=6   | n=7   |
|-------------------|-------|-------|-------|-------|-------|-------|-------|-------|
| Small Linear      | 66.15 | 68.83 | 71.35 | 74.46 | 77.53 | 81.09 | 84.40 | 87.69 |
| Small ANFIS (k=1) | 64.68 | 67.20 | 69.78 | 72.75 | 75.97 | 79.55 | 82.90 | 86.33 |
| Small DCNFIS (k=1)| 65.46 | 67.67 | 70.12 | 72.98 | 76.23 | 79.78 | 83.64 | 87.65 |
| Large Linear h512 | 66.24 | 68.79 | 71.17 | 74.26 | 77.59 | 81.05 | 84.26 | 87.67 |
| Large ANFIS (k=4) | 65.63 | 68.18 | 70.56 | 73.77 | 77.12 | 80.61 | 84.21 | 87.67 |
| Large DCNFIS (k=4)| 65.14 | 67.41 | 69.92 | 72.88 | 76.21 | 79.45 | 83.71 | 87.67 |

**Abstain** (never reveal not-visible concepts — paper method; curves plateau below the oracle ceiling because invisible groups keep the model's prediction):

| Head              | n=0   | n=1   | n=2   | n=3   | n=4   | n=5   | n=6   | n=7   |
|-------------------|-------|-------|-------|-------|-------|-------|-------|-------|
| Small Linear      | 66.15 | 68.46 | 70.69 | 73.14 | 75.88 | 78.76 | 81.47 | 84.31 |
| Small ANFIS (k=1) | 64.68 | 66.86 | 69.16 | 71.51 | 74.25 | 77.14 | 80.00 | 82.95 |
| Small DCNFIS (k=1)| 65.46 | 67.43 | 69.51 | 71.87 | 74.58 | 77.38 | 80.59 | 83.75 |
| Large Linear h512 | 66.24 | 68.46 | 70.54 | 72.95 | 75.81 | 78.58 | 81.25 | 84.24 |
| Large ANFIS (k=4) | 65.63 | 67.86 | 69.91 | 72.56 | 75.39 | 78.03 | 81.07 | 84.08 |
| Large DCNFIS (k=4)| 65.14 | 67.09 | 69.26 | 71.68 | 74.35 | 77.00 | 80.34 | 83.68 |

**Zero** (reveal not-visible concepts as 0 — repo behavior; interventions barely help and DCNFIS even regresses, because forcing invisible groups to 0 injects wrong concepts):

| Head              | n=0   | n=1   | n=2   | n=3   | n=4   | n=5   | n=6   | n=7   |
|-------------------|-------|-------|-------|-------|-------|-------|-------|-------|
| Small Linear      | 66.15 | 66.73 | 67.43 | 67.90 | 68.90 | 70.07 | 70.76 | 71.64 |
| Small ANFIS (k=1) | 64.68 | 65.10 | 65.75 | 66.24 | 67.09 | 68.16 | 68.88 | 69.75 |
| Small DCNFIS (k=1)| 65.46 | 64.65 | 63.99 | 64.00 | 63.73 | 63.83 | 64.38 | 64.64 |
| Large Linear h512 | 66.24 | 66.42 | 66.45 | 67.02 | 67.49 | 67.94 | 68.34 | 68.96 |
| Large ANFIS (k=4) | 65.63 | 65.94 | 66.24 | 66.76 | 67.66 | 68.38 | 69.19 | 70.27 |
| Large DCNFIS (k=4)| 65.14 | 64.56 | 64.14 | 64.39 | 64.45 | 64.75 | 65.40 | 66.01 |

**Takeaways**:
- Interventions are monotone and effective under **oracle**: every head climbs from ~65% to its ~86–88% GT ceiling over 7 group reveals (~3pp per group). All six heads track within ~1.5pp; Linear and DCNFIS lead, ANFIS (k=1) trails slightly.
- The **abstain → oracle** gap is the visibility tax: with only 7 groups, ~84% (abstain) vs ~88% (oracle) at full reveal — invisible groups that can't be corrected cap the achievable accuracy ~3–4pp below the GT ceiling.
- **Zero** is the failure mode: revealing not-visible concepts as 0 helps barely (Linear/ANFIS gain ~3–5pp over 7 reveals) and *hurts* the fuzzy heads (DCNFIS drops below its n=0 baseline), confirming the invisible-concept handling — not the head family — dominates intervention behavior at this bottleneck width.
- Shrinking to 22 concepts did not make group intervention more efficient per user action than the full-112 Exp 4 setting; the per-group gains are bounded by the modest 22-concept GT ceiling (~88%) rather than by head capacity.


## Experiment 10: Annotation-Uncertainty Concepts — Does Graded Supervision Separate ANFIS from Linear?

### Motivation

At a 22-concept **class-level** bottleneck every image of a species receives the
**identical** binary concept vector (`attribute_label` is a per-class majority
vote). So the C→Y map is effectively a 200-row lookup table, and an ANFIS's fuzzy
firing strengths are constant within a class — there is nothing for the
nonlinearity to bite on. This is why Exp 9 finds linear ≈ ANFIS ≈ DCNFIS within
~1.5pp: with first-order consequents (`wx + b`) and degenerate within-class
inputs, the head family cannot matter.

The one field in the pkls that **varies per image within a class** is
`attribute_certainty` (312-long annotator certainty: 1 = not visible, 2 =
guessing, 3 = probably, 4 = definitely). Modulating the constant class binary by
this per-image certainty injects genuine instance-level variation into otherwise
identical vectors, and places inputs in the *interior* of [0, 1] where Gaussian
membership functions are most discriminative. **Hypothesis**: graded,
uncertainty-aware concepts give the fuzzy heads (ANFIS / DCNFIS) a handle that a
linear head cannot exploit, so an ANFIS *trained on uncertainty* should respond
to human interventions more efficiently — a **steeper TTI curve** (higher
accuracy gained per group revealed) — than the linear head.

The "constant inputs" degeneracy is strictly true only in the **GT/independent
setting (Exp 8)**: in the sequential setting (Exp 9) Stage-1 already emits soft
sigmoid probabilities that vary per image, and ANFIS still tied linear. So Exp 10
runs **both** settings — the ceiling probe is the clean test of the mechanism, the
sequential pipeline is the realistic test of whether *human* certainty adds signal
beyond the model's own predicted confidence.

### Concept subset (identical to Exp 8 / Exp 9 — 22 concepts, 7 groups)

```bash
SUBSET="0,1,2,3,37,38,39,40,41,42,43,44,51,52,76,77,86,87,88,99,100,101"
```

| Group | Name             | # concepts | Subset positions | Orig 112 positions |
|-------|------------------|-----------|------------------|--------------------|
| 1 | has_bill_shape    | 4 | 0–3   | 0,1,2,3 |
| 2 | has_head_pattern  | 2 | 4–5   | 37,38 |
| 3 | has_breast_color  | 6 | 6–11  | 39–44 |
| 4 | has_bill_length   | 2 | 12–13 | 51,52 |
| 5 | has_wing_shape    | 2 | 14–15 | 76,77 |
| 6 | has_tail_pattern  | 3 | 16–18 | 86,87,88 |
| 7 | has_bill_color    | 3 | 19–21 | 99,100,101 |

### Certainty → soft concept mapping

For each (image, concept), take the **class binary** `b ∈ {0,1}` and the
**per-image certainty** `c ∈ {1,2,3,4}` (312-certainty sliced to the 22 columns via
`selected_attr_ids.json`) and produce a soft target in [0, 1]:

| Certainty | Meaning      | b = 1 → | b = 0 → |
|-----------|--------------|---------|---------|
| 4 | definitely  | 1.0 | 0.0 |
| 3 | probably    | 0.7 | 0.3 |
| 2 | guessing    | 0.5 | 0.5 |
| 1 | not visible | **keep hard class value** (1.0 / 0.0) | **keep hard class value** |

Guessing collapses to fully uncertain (0.5) by design; not-visible keeps the hard
class value (no softening, consistent with how the class labels were built).
Thresholding any soft target at 0.5 recovers the hard class binary, so concept
accuracy is always scored against the **hard class binary** for comparability with
Exp 9 (96.48% Stage-1 ceiling).

**Native 22-d labels (no `--concept_indices`).** Unlike Exp 9 — which stores the
112-d `attribute_label` and slices it to 22 with `--concept_indices "$SUBSET"` at
every stage — Exp 10's builder writes the concepts **natively at 22-d** in
`SUBSET` order. It emits three 22-d tables keyed by `image_id`: `soft` (the
certainty-modulated values), `hard` (the plain class binary sliced to the 22
columns, used for scoring and TTI reveal), and `shuffled` (the leakage control).
Because the source is already the subset, **`--concept_indices` is dropped
everywhere in Exp 10**; Stage-1 builds a 22-output head from the returned vector
length, and Exp 9.4's `tti_cy_subset.py` already auto-detects a native-22 Stage-1.
The only cross-frame dependency is the 312→22 certainty slice
(`selected_attr_ids[SUBSET]`), shared by the builder and the TTI visibility step,
so it is defined once (in `src/check_cert_entropy.py`: `soft_value`, `SUBSET_112`,
and the `selected_attr_ids[SUBSET]` mapping).

### Step 0 — Within-class certainty pre-check (go / no-go)

The entire premise is that certainty **varies within a class** for these 22
concepts. If, after slicing the 312-certainty to the 22 columns, certainty is
nearly constant within each species, the modulated vectors collapse back to
near-identical-per-class and the mechanism is dead on arrival. Before any
training, compute a cheap descriptive diagnostic on the train split:

- Per concept × class: the distribution / entropy of the 22-sliced certainty.
- Fraction of (class, concept) cells whose certainty is effectively constant
  (e.g. >95% of images share one certainty level).
- Mean within-class certainty entropy, and how many of the 22 concepts carry
  meaningful per-image variation.

**Go** if a non-trivial share of concepts vary within class; **no-go** (or expect
a null result) if certainty is essentially constant per species. This runs in
seconds and gates the expensive training.

```bash
python src/check_cert_entropy.py --split train
python src/check_cert_entropy.py --split test     # the split interventions run on
# → outputs/exp10/cert_precheck{,_test}.json
```

**Result (already run): GO.** Within-class soft-value std = **0.1618** on both
train and test; within-class certainty entropy ≈ **1.37 bits** (of 2.0 max);
**22/22** concepts vary; the modulation moves **~36%** of all image-concept cells
off the hard class binary; only ~0.1–0.2% of (class, concept) cells are constant.
Certainty composition: ~53% definitely, ~30% probably, ~7% guessing, ~10%
not-visible. The "constant inputs within a class" degeneracy is genuinely broken
for these 22 concepts — the mechanism has fuel.

### 10.1 — GT-ceiling probe (= Exp 8 analog, uncertainty inputs)

Train all C→Y **heads** (linear / ANFIS / DCNFIS, small k=1 and large k=4; linear
small 22→200 and large 22→512→200) directly on the **certainty-modulated** 22-d
class concepts — **no Stage-1 backbone**. Inputs and targets both use the soft
mapping above, available per-image at train and test. Baseline = the hard-concept
Exp 8 numbers.

**Metrics**: val / test label accuracy per head; the **ANFIS − linear** and
**DCNFIS − linear** gaps; whether the 22-concept ceiling rises above the ~88%
hard-concept ceiling (Exp 9).

```bash
# one-time: build native 22-d class-level certainty-modulated concepts
# (soft + hard + shuffled control), in SUBSET order, keyed by image_id
python src/build_class_cert_labels.py        # → data/class_cert/class_cert_labels.pt
#   {"soft":{id:[22]}, "hard":{id:[22]}, "shuffled":{id:[22]}, "subset_112":[...], "cert_cols_312":[...]}

# independent C→Y ceiling on soft-certainty inputs (mirrors exp8.sh; no --concept_indices)
bash exp10_ceiling.sh
#   overrides: SEED=1 RULES_SMALL=1 RULES_LARGE=4 HEADS="linear anfis dcnfis"
#              CONCEPT_SOURCE=class_cert_soft
# → outputs/exp10/ceiling/summary.json
```

### 10.2 — Sequential pipeline (= Exp 9 analog, soft Stage-1 targets)

Certainty enters as **soft Stage-1 targets**: retrain the 22-output InceptionV3
Stage-1 to regress the certainty-modulated soft concepts (BCE-with-logits on soft
targets — the Exp 5 "soft" mechanism, no loss change), then train all 6 Stage-2
heads sequentially on the predicted concepts. Everything else matches Exp 9.

```bash
LOG=outputs/exp10/seq   # native 22-d source → no --concept_indices anywhere

# Stage 1 (X→C, 22-output, soft certainty targets) + Stage 2 linear (C→Y)
python src/train_sequential.py \
    --concept_label_source class_cert_soft \
    --classifier linear --seed 1 --log_dir $LOG
STAGE1=$LOG/seed_1_linear/stage1/best_model_1.pth

# Stage 2: ANFIS + DCNFIS, small (k=1) and large (k=4), seeds 1-3, reusing the soft Stage-1
for SEED in 1 2 3; do
  for K in 1 4; do
    python src/train_sequential.py --classifier anfis  --num_rules $K --seed $SEED \
        --skip_stage1 --stage1_ckpt $STAGE1 --log_dir $LOG
    python src/train_sequential.py --classifier dcnfis --num_rules $K --seed $SEED \
        --skip_stage1 --stage1_ckpt $STAGE1 --log_dir $LOG
  done
  [ "$SEED" != "1" ] && python src/train_sequential.py --classifier linear --seed $SEED \
      --skip_stage1 --stage1_ckpt $STAGE1 --log_dir $LOG
  python src/train_sequential.py --classifier linear --hidden_dim 512 --seed $SEED \
      --skip_stage1 --stage1_ckpt $STAGE1 --log_dir $LOG
done

# Cache predicted concepts + eval, scored vs the native 22-d hard class binary
python src/make_concept_dataset.py --stage1_ckpt $STAGE1 \
    --concept_label_source class_cert_hard \
    --out_dir $LOG/concept_dataset
# eval_sequential.py per seed, small trio then large trio (as in Exp 9.2),
#   --concept_label_source class_cert_hard
```

### 10.3 — Shuffled-certainty control

Rules out that gains come merely from soft inputs carrying more bits than 0/1.
Rebuild the soft concepts with each image's 22-certainty vector **randomly
permuted across images** (same marginal distribution of soft values, no per-image
meaning), then retrain each head (ceiling probe is enough; one extra run per
head). If the soft-modulation gain appears with **real** certainty but vanishes
with **shuffled**, the per-image signal is genuine; if both gain equally, the
effect is just added input entropy.

```bash
CONCEPT_SOURCE=class_cert_shuffled bash exp10_ceiling.sh   # → outputs/exp10/ceiling_shuffled/
```

### 10.4 — Intervention protocol (= Exp 9.4, uncertainty-trained heads)

Same 7-group reveal sweep as Exp 9.4 (`tti_cy_subset.py`, n = 0…7 groups revealed,
n_trials random orderings, max over trials, seeds 1–3, mean ± std). **On reveal,
the group is set to its hard GT binary** (one concept → 1, rest → 0) — the
standard human correction — *not* the soft value. The heads under test are the
**uncertainty-trained** Exp 10.2 heads; the n=0 vector comes from the soft Stage-1.
Run all three visibility policies (abstain / zero / oracle) as in Exp 9.4.

**Primary success criterion**: the ANFIS (and DCNFIS) TTI curve has a **higher
rate of change** — more accuracy recovered per group revealed — than the linear
head, *because* it was trained on uncertainty. Report per-head TTI slope (e.g.
mean accuracy gain per group, or a fitted slope over n = 0…7) under oracle, and
compare directly against the Exp 9.4 (hard-trained) slopes: the claim is that
uncertainty training **steepens** the fuzzy heads' intervention response relative
to both linear and to their own Exp 9 baseline.

```bash
bash tti_exp10.sh
#   overrides: POLICIES="abstain zero oracle" SEEDS="1 2 3" N_TRIALS=5
#              STAGE1=outputs/exp10/seq/seed_1_linear/stage1/best_model_1.pth
# → outputs/exp10/tti/<policy>/<run_prefix>_seed<seed>/  then plot_tti overlays + slope table
python src/plot_tti.py --tti_dir outputs/exp10/tti --out_dir outputs/exp10/plots
```

### Success criteria (write down before running)

1. **Mechanism (ceiling, 10.1)**: ANFIS − linear and DCNFIS − linear gaps **widen**
   vs Exp 8, and/or the 22-concept ceiling **rises above ~88%**.
2. **Interventions (10.4)**: ANFIS / DCNFIS TTI **slope** exceeds the linear slope
   and exceeds their own Exp 9.4 hard-trained slope. *This is the headline.*
3. **Control (10.3)**: the 10.1 gain survives real certainty but not shuffled.
4. **Honest null**: if all heads gain equally (and the shuffled control matches
   real), the conclusion is that graded uncertainty adds linearly-usable signal
   only — consistent with Exp 9, and still a clean result.
