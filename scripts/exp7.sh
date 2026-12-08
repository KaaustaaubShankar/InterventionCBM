#!/usr/bin/env bash
# Experiment 7 — C→Y heads trained directly on GT instance concepts.
#
# Trains all three Stage-2 heads (linear, ANFIS, DCNFIS) directly on the
# per-image instance concept vectors in data/instance_concepts/instance_labels.pt
# (built by src/build_instance_labels.py).  NO Stage-1 backbone is involved: this
# measures the concept ceiling — given perfect (human) instance concepts, how well
# can each head separate the 200 classes — under both regimes:
#
#   hard   binary present/visible      values in {0, 1}
#   soft   certainty-graded presence   values in {0, 0.65, 0.85, 0.95}
#
# Train on `train`, select the best checkpoint on `val`, report `test`.
# Cheap (small heads on 112-dim vectors) — runs fine on CPU.
#
# Outputs:
#   experiment_7/<regime>/seed_<seed>_<tag>/best_model_<seed>.pth
#   experiment_7/<regime>/seed_<seed>_<tag>/{metrics.csv,result.json,args.json}
#   experiment_7/summary.json , experiment_7/summary.png
#
# Override via env: SEED=, NUM_RULES=, REGIMES="hard soft", HEADS="linear anfis dcnfis".
set -euo pipefail

cd "$(dirname "$0")"   # repo root, so relative data/ paths resolve

SEED="${SEED:-1}"
NUM_RULES="${NUM_RULES:-4}"
REGIMES="${REGIMES:-hard soft}"
HEADS="${HEADS:-linear anfis dcnfis}"

for REGIME in $REGIMES; do
  for HEAD in $HEADS; do
    echo "================ Exp 7 | regime=${REGIME} | head=${HEAD} ================"
    python src/train_instance_cy.py \
        --regime "$REGIME" --classifier "$HEAD" \
        --num_rules "$NUM_RULES" --seed "$SEED"
  done
done

echo "================ Exp 7 | summary ================"
python src/summarize.py
