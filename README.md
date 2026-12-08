# InterventionCBM — Fuzzy Concept Bottleneck Models & Test-Time Intervention

Concept Bottleneck Models (CBMs) first predict human-understandable **concepts**
from an input, then predict the **label** from those concepts. Because the
concepts are exposed, a human can *intervene* at test time — correct a wrong
concept and watch the prediction update.

This project reproduces the CBM pipeline on the CUB-200-2011 bird dataset and
asks a focused question:

> **Does replacing the linear concept→label head with an interpretable
> neuro-fuzzy predictor (ANFIS / DCNFIS) change how well the model responds to
> human intervention?**

It builds directly on **Koh et al., "Concept Bottleneck Models" (ICML 2020)**
([paper PDF](readings/original_cbm.pdf),
[original code](https://github.com/yewsiang/ConceptBottleneck)) and keeps the
paper's training recipes (sequential / independent / joint, InceptionV3 X→C
backbone, 112 CUB attributes) so the comparison is apples-to-apples.

---

## What's in it

- **Faithful CBM replication.** Sequential, independent, and joint bottleneck
  training with the paper's exact hyperparameters (`src/train_sequential.py`,
  `src/train_independent.py`, `src/train.py`).
- **A fuzzy label predictor.** `FirstOrderANFISClassifier` and `DCNFISClassifier`
  (`src/model.py`) replace the linear concept→label head with a first-order
  ANFIS / deep convolutional neuro-fuzzy system whose rules are inspectable.
- **Group-level test-time intervention** reproducing the paper's CUB protocol
  (`src/tti.py`): sweep the fraction of concept *groups* corrected and measure
  the accuracy lift, matched linear-vs-fuzzy, averaged over seeds.
- **Interpretability probes** for the fuzzy models — rule firing, membership
  functions, gate behaviour (`src/probe_anfis_gate.py`, `src/plot_membership.py`,
  `src/plot_firing_probe.py`).

## Key results

On CUB-200-2011 (112 concepts, InceptionV3 backbone, sequential training):

| Metric | Value |
|---|---|
| Concept (Stage-1 X→C) accuracy | **96.9%** |
| Label accuracy with **ground-truth** concepts | ~99–100% |
| Label accuracy with **predicted** concepts | ~76.6% |

That ~23-point gap is exactly what test-time intervention closes. Following the
paper's CUB protocol — correcting concept *groups* (all 28), oracle corrections,
mean over 3 seeds — intervention lifts top-1 test accuracy from ~76% (predicted
concepts) to ~100% (all groups corrected):

| Head | No intervention | All 28 groups corrected | Gain |
|---|---|---|---|
| Linear (small) | 76.7% | 99.3% | +22.6 pp |
| DCNFIS (small) | 75.3% | **99.8%** | +24.5 pp |
| Linear (large, h=512) | 76.6% | **100.0%** | +23.4 pp |
| DCNFIS (large, k=4) | 75.4% | 99.8% | +24.4 pp |

**Takeaway:** the fuzzy head is *competitive with or slightly better than* the
linear baseline — matching it at large scale and beating it at small scale — while
exposing inspectable rules. Intervention remains highly effective through the
fuzzy predictor, reproducing the paper's central finding.

### Beyond the paper

Two further lines of work extend the CBM setup (full write-ups and per-seed
tables in [`docs/experiment_protocol.md`](docs/experiment_protocol.md)):

- **22-concept bottleneck intervention (Exp 9).** Intervention on a compact
  22-concept / 7-group bottleneck (a subset of the 112 attributes) instead of the
  full 28 groups, comparing the linear and ANFIS/DCNFIS heads under the same sweep
  — `src/train_cy_subset.py`, `src/tti_cy_subset.py`, `scripts/exp9*.sh`,
  `outputs/exp9/`.
- **Annotation-uncertainty concepts (Exp 10–11).** Supervising concepts with
  graded annotator-certainty targets (built from the CUB certainty fields) to test
  whether softer supervision separates ANFIS from the linear head —
  `src/build_class_cert_labels.py`, `src/build_class_cert_labels_112.py`,
  `src/check_cert_entropy.py`, `scripts/exp10*.sh`, `scripts/exp11.sh`,
  `outputs/exp10/`, `outputs/exp11/`.

> Full protocol, every experiment, and per-seed tables:
> [`docs/experiment_protocol.md`](docs/experiment_protocol.md).

---

## Repository map

| Path | Contents |
|---|---|
| `src/` | All Python (see table below). Run scripts from the repo root. |
| `scripts/` | Experiment runner shell scripts (`exp*.sh`, `tti_exp*.sh`, …). |
| `docs/` | Experiment protocol and training-protocol notes. |
| `outputs/` | Per-experiment results — metrics (`.json`/`.csv`) and plots (`.png`). Model weights are not versioned. |
| `data/` | Datasets & derived labels — **not versioned**; see [`data/README.md`](data/README.md). |
| `readings/` | The Concept Bottleneck Models paper (reference). |
| `site/` | A one-page static project explainer (`index.html`) with an interactive intervention demo — deploys to Netlify / GitHub Pages. |

### `src/` by role

| Role | Files |
|---|---|
| **Data & labels** | `data.py` (CUB dataset + concept loading), `make_concept_dataset.py` (cache frozen X→C predictions), `build_class_cert_labels.py`, `build_class_cert_labels_112.py`, `check_cert_entropy.py` (annotation-certainty labels, Exp 10–11) |
| **Models** | `model.py` — `InceptionV3Encoder`, `ConceptPredictor` (X→C), `ConceptClassifier` (linear C→Y), `MLPClassifier`, `FirstOrderANFISClassifier`, `DCNFISClassifier`, `JointCBM` |
| **Training** | `train_sequential.py`, `train_independent.py`, `train.py` (joint), `train_cy_subset.py` (22-concept bottleneck, Exp 9) |
| **Test-time intervention** | `tti.py` (group-level intervention sweep), `tti_cy_subset.py`, `tti_slope.py` |
| **Evaluation** | `eval_sequential.py` (concept acc, GT vs predicted label acc, gap), `summarize.py` |
| **Interpretability & plots** | `probe_anfis_gate.py`, `plot_membership.py`, `plot_firing_probe.py`, `plot_tti.py`, `plot_tti_combined.py` |

---

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Get the data (CUB images + preprocessed concept pickles) by following
[`data/README.md`](data/README.md).

## Running an experiment

Example — the sequential replication baseline (Experiment 1):

```bash
# Stage 1 (X→C) + Stage 2 (C→Y, linear)
python src/train_sequential.py --classifier linear --seed 1 --log_dir outputs/exp1

# Cache predicted concept vectors (reused by later experiments)
python src/make_concept_dataset.py \
    --stage1_ckpt outputs/exp1/seed_1_linear/stage1/best_model_1.pth \
    --out_dir     outputs/exp1/concept_dataset

# Evaluate: concept acc, GT acc, predicted acc, gap
python src/eval_sequential.py \
    --stage1_ckpt outputs/exp1/seed_1_linear/stage1/best_model_1.pth \
    --linear_ckpt outputs/exp1/seed_1_linear/stage2_linear/best_model_1.pth \
    --out_dir     outputs/exp1/eval
```

End-to-end runners live under `scripts/` (e.g. `scripts/small_anfis.sh`,
`scripts/large_linear.sh`, `scripts/tti.sh`); the full protocol with all commands
and settings is in [`docs/experiment_protocol.md`](docs/experiment_protocol.md).

---

## Acknowledgements

Builds on *Concept Bottleneck Models* (Koh, Nguyen, Tang, Mussmann, Pierson, Kim,
Liang; ICML 2020) and the Caltech-UCSD Birds-200-2011 dataset.
