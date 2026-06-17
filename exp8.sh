#!/usr/bin/env bash
# Experiment 8 — C→Y heads trained directly on a SUBSET of GT instance concepts.
#
# Same setup as Experiment 7 (all three Stage-2 heads — linear, ANFIS, DCNFIS —
# trained directly on the per-image instance concept vectors in
# data/instance_concepts/instance_labels.pt, NO Stage-1 backbone), but the
# 112-dim instance vector is first restricted to 7 interpretable attribute
# groups (22 concepts) before it reaches each head:
#
#   has_bill_shape    0,1,2,3        has_wing_shape    76,77
#   has_head_pattern  37,38          has_tail_pattern  86,87,88
#   has_breast_color  39,40,41,42,43,44   has_bill_color  99,100,101
#   has_bill_length   51,52
#
# This measures the concept ceiling under a deliberately impoverished,
# interpretable bottleneck — given only these groups, how well can each head
# still separate the 200 classes — under both regimes:
#
#   hard   binary present/visible      values in {0, 1}
#   soft   certainty-graded presence   values in {0, 0.65, 0.85, 0.95}
#
# Heads (the "large" config, matching Exp 7): linear = 22->512->200 MLP,
# ANFIS / DCNFIS = k=4 rules per class.
#
# Train on `train`, select the best checkpoint on `val`, report `test`.
# Cheap (small heads on 22-dim vectors) — runs fine on CPU.
#
# Outputs:
#   outputs/experiment_8/<regime>/seed_<seed>_<tag>/best_model_<seed>.pth
#   outputs/experiment_8/<regime>/seed_<seed>_<tag>/{metrics.csv,result.json,args.json}
#   outputs/experiment_8/summary.json , outputs/experiment_8/summary.png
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
    echo "================ Exp 8 | regime=${REGIME} | head=${HEAD} ================"
    python src/train_instance_cy_subset.py \
        --regime "$REGIME" --classifier "$HEAD" \
        --num_rules "$NUM_RULES" --seed "$SEED"
  done
done

echo "================ Exp 8 | summary ================"
python src/summarize_exp8.py
