# Experiment 8 — C→Y heads on a *subset* of ground-truth instance concepts

Same setup as **Experiment 7** — train the three Stage-2 label heads
(**linear**, **ANFIS**, **DCNFIS**) directly on the per-image **instance**
concept vectors in `data/instance_concepts/instance_labels.pt`, with **no
Stage-1 backbone** — but the 112-dim instance vector is first **restricted to 7
interpretable attribute groups (22 concepts)** before it reaches each head.

Where Exp 7 measures the concept ceiling given *all* 112 perfect instance
concepts, Exp 8 measures it given only this small, human-interpretable
bottleneck: *given just these 7 attribute groups, how far can each head still
separate the 200 CUB classes?*

## Concept subset (0-indexed columns into the 112-vector)

| Group              | Columns                  | # |
|--------------------|--------------------------|---|
| `has_bill_shape`   | 0, 1, 2, 3               | 4 |
| `has_head_pattern` | 37, 38                   | 2 |
| `has_breast_color` | 39, 40, 41, 42, 43, 44   | 6 |
| `has_bill_length`  | 51, 52                   | 2 |
| `has_wing_shape`   | 76, 77                   | 2 |
| `has_tail_pattern` | 86, 87, 88               | 3 |
| `has_bill_color`   | 99, 100, 101             | 3 |
| **Total**          |                          | **22** |

These columns are defined in `src/train_instance_cy_subset.py` (`CONCEPT_GROUPS`)
and verified against `data/instance_concepts/selected_attr_ids.json` names.

## Regimes

| Regime  | Concept values            | Meaning                          |
|---------|---------------------------|----------------------------------|
| `hard`  | `{0, 1}`                  | binary present / visible         |
| `soft`  | `{0, 0.65, 0.85, 0.95}`   | certainty-graded presence        |

## Protocol

- **Input**: 22-dim instance concept subset per image (hard or soft).
- **Target**: CUB class label (200-way).
- **Split**: train on `train`, select the best checkpoint on `val`, report `test`.
- **Optim**: `SGD(lr=1e-3, momentum=0.9, wd=4e-5)`, `StepLR(step=1000, γ=0.1)`,
  up to 1000 epochs, early stop if val accuracy stalls for 100 epochs.
- **Heads** (the "large" config, matching Exp 7): linear = `22→512→200` MLP;
  ANFIS / DCNFIS = `k=4` rules per class.

Small heads on 22-dim vectors — runs on CPU.

## Run

```bash
bash exp8.sh
# overrides: SEED=1 NUM_RULES=4 REGIMES="hard soft" HEADS="linear anfis dcnfis"
```

Or a single head:

```bash
python src/train_instance_cy_subset.py --regime hard --classifier dcnfis --num_rules 4
# custom column subset instead of the 7 default groups:
python src/train_instance_cy_subset.py --regime hard --classifier linear \
    --concept_indices 0,1,2,3,99,100,101
```

## Files

```
exp8.sh                                        driver: all heads × both regimes + summary (repo root)
src/train_instance_cy_subset.py                one head on one regime, restricted to the subset
src/summarize_exp8.py                          aggregate result.json → summary.{json,png}
outputs/experiment_8/                          outputs (this folder)
  <regime>/seed_<seed>_<tag>/
      best_model_<seed>.pth                    best (val-selected) checkpoint
      metrics.csv                              per-epoch train/val curves
      result.json                              best_val_acc, test_acc, params, concept_indices
  summary.json , summary.png                   cross-head / cross-regime comparison
```

## Results

_Populated by `src/summarize_exp8.py` after `exp8.sh` completes (seed 1, k=4 rules)._

<!-- RESULTS_TABLE -->

See `summary.png` for the grouped bar chart (hard vs soft test accuracy per head).
Compare against Exp 7's full-112 summary to read off how much accuracy the
22-concept interpretable bottleneck gives up.
