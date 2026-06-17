# Experiment 7 — C→Y heads on ground-truth *instance* concepts

Train the three Stage-2 label heads — **linear**, **ANFIS**, **DCNFIS** —
directly on the per-image **instance** concept vectors in
`data/instance_concepts/instance_labels.pt` (built by
`src/build_instance_labels.py`). There is **no Stage-1 backbone**: the heads see
the human instance concepts as input, so this measures the *concept ceiling* —
given perfect instance concepts, how separable are the 200 CUB classes for each
head — under both annotation regimes.

| Regime  | Concept values            | Meaning                          |
|---------|---------------------------|----------------------------------|
| `hard`  | `{0, 1}`                  | binary present / visible         |
| `soft`  | `{0, 0.65, 0.85, 0.95}`   | certainty-graded presence        |

This is the *independent* CBM setting (C→Y on GT concepts), but on instance
labels instead of the class-level majority-vote labels used in Exp 1–4, and it
adds the DCNFIS head that Exp 5 did not train.

## Protocol

- **Input**: 112-dim instance concept vector per image (hard or soft).
- **Target**: CUB class label (200-way).
- **Split**: train on `train`, select the best checkpoint on `val`, report `test`.
- **Optim**: `SGD(lr=1e-3, momentum=0.9, wd=4e-5)`, `StepLR(step=1000, γ=0.1)`,
  up to 1000 epochs, early stop if val accuracy stalls for 100 epochs.
- **Heads** (defaults): linear = plain `112→200`; ANFIS / DCNFIS = `k=4` rules
  per class (matches the "large" config from Exp 5/6).

Small heads on 112-dim vectors — runs on CPU.

## Run

```bash
bash exp7.sh
# overrides: SEED=1 NUM_RULES=4 REGIMES="hard soft" HEADS="linear anfis dcnfis"
```

Or a single head:

```bash
python src/train_instance_cy.py --regime hard --classifier dcnfis --num_rules 4
```

## Files

```
exp7.sh                                        driver: all heads × both regimes + summary (repo root)
src/train_instance_cy.py                       one head on one regime
src/summarize.py                               aggregate result.json → summary.{json,png}
experiment_7/                                  outputs (this folder)
  <regime>/seed_<seed>_<tag>/
      best_model_<seed>.pth                   best (val-selected) checkpoint
      metrics.csv                             per-epoch train/val curves
      result.json                             best_val_acc, test_acc, params
  summary.json , summary.png                  cross-head / cross-regime comparison
```

## Results

_Populated by `src/summarize.py` after `exp7.sh` completes (seed 1, k=4 rules)._

<!-- RESULTS_TABLE -->

See `summary.png` for the grouped bar chart (hard vs soft test accuracy per head).
