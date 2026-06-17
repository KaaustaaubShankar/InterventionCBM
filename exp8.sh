#!/usr/bin/env bash
# Experiment 8 — C→Y heads trained directly on a SUBSET of class-level GT concepts.
#
# Same setup as Experiment 7 (all three Stage-2 heads — linear, ANFIS, DCNFIS —
# trained directly on the GT concept vectors, NO Stage-1 backbone), but the
# concepts are the class-level binary `attribute_label` (112-d) from the
# data/class_attr_data_10 pkls, first restricted to 7 interpretable attribute
# groups (22 concepts) before they reach each head:
#
#   has_bill_shape    0,1,2,3        has_wing_shape    76,77
#   has_head_pattern  37,38          has_tail_pattern  86,87,88
#   has_breast_color  39,40,41,42,43,44   has_bill_color  99,100,101
#   has_bill_length   51,52
#
# This measures the concept ceiling under a deliberately impoverished,
# interpretable bottleneck — given only these groups, how well can each head
# still separate the 200 classes.  The class concept vectors are binary
# (values in {0, 1}), so there is no hard/soft regime here.
#
# Heads (the "large" config, matching Exp 7): linear = 22->512->200 MLP,
# ANFIS / DCNFIS = k=4 rules per class.
#
# Train on `train`, select the best checkpoint on `val`, report `test`.
# Cheap (small heads on 22-dim vectors) — runs fine on CPU.
#
# Outputs:
#   outputs/experiment_8/seed_<seed>_<tag>/best_model_<seed>.pth
#   outputs/experiment_8/seed_<seed>_<tag>/{metrics.csv,result.json,args.json}
#   outputs/experiment_8/summary.json , outputs/experiment_8/summary.png
#
# Override via env: SEED=, NUM_RULES=, HEADS="linear anfis dcnfis".
set -euo pipefail

cd "$(dirname "$0")"   # repo root, so relative data/ paths resolve

SEED="${SEED:-1}"
NUM_RULES="${NUM_RULES:-4}"
HEADS="${HEADS:-linear anfis dcnfis}"

for HEAD in $HEADS; do
  echo "================ Exp 8 | head=${HEAD} ================"
  python src/train_cy_subset.py \
      --classifier "$HEAD" \
      --num_rules "$NUM_RULES" --seed "$SEED"
done

echo "================ Exp 8 | summary ================"
python src/summarize_exp8.py
