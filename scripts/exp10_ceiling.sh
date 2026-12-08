#!/usr/bin/env bash
# Experiment 10.1 / 10.3 — GT-ceiling probe on certainty-modulated concepts.
#
# Independent C→Y heads (linear / ANFIS / DCNFIS, small k=1 and large k=4) trained
# directly on the NATIVE 22-d certainty-modulated class concepts — NO Stage-1
# backbone (the Exp 8 analog with uncertainty inputs). Inputs and targets both use
# the soft mapping; the class label is the target.
#
#   small:  linear 22->200          ANFIS k=1        DCNFIS k=1
#   large:  linear 22->512->200     ANFIS k=4        DCNFIS k=4
#
# Unlike Exp 8 (--concept_indices slices the 112-vector), Exp 10's source is the
# native 22-d table built by build_class_cert_labels.py, so NO --concept_indices.
#
# CONCEPT_SOURCE selects the regime and the output dir:
#   class_cert_soft     -> outputs/exp10/ceiling           (10.1, the mechanism)
#   class_cert_shuffled -> outputs/exp10/ceiling_shuffled  (10.3, leakage control)
#   class_cert_hard     -> outputs/exp10/ceiling_hard      (hard-concept reference)
#
# 10.3 control:  CONCEPT_SOURCE=class_cert_shuffled bash exp10_ceiling.sh
#
# Outputs:
#   <OUT>/seed_<seed>_<tag>/{best_model_<seed>.pth,result.json,metrics.csv,args.json}
#   <OUT>/summary.json , <OUT>/summary.png   (via summarize_exp8.py)
#
# Override via env: SEEDS="1", RULES_SMALL=1, RULES_LARGE=4, HIDDEN=512,
#                   HEADS="linear anfis dcnfis", CONCEPT_SOURCE=, OUT=, LABELS=.
set -euo pipefail

cd "$(dirname "$0")"   # repo root, so relative data/ paths resolve

SEEDS="${SEEDS:-1}"
RULES_SMALL="${RULES_SMALL:-1}"
RULES_LARGE="${RULES_LARGE:-4}"
HIDDEN="${HIDDEN:-512}"
HEADS="${HEADS:-linear anfis dcnfis}"
CONCEPT_SOURCE="${CONCEPT_SOURCE:-class_cert_soft}"
LABELS="${LABELS:-data/class_cert/class_cert_labels.pt}"

# Output dir defaults to a regime-specific folder so soft / shuffled / hard runs
# never overwrite each other; override with OUT=.
case "$CONCEPT_SOURCE" in
  class_cert_soft)     OUT="${OUT:-outputs/exp10/ceiling}" ;;
  class_cert_shuffled) OUT="${OUT:-outputs/exp10/ceiling_shuffled}" ;;
  class_cert_hard)     OUT="${OUT:-outputs/exp10/ceiling_hard}" ;;
  *) echo "ERROR: CONCEPT_SOURCE must be a class_cert_* source, got '$CONCEPT_SOURCE'" >&2; exit 1 ;;
esac

# Build the native 22-d labels on demand (one-time, seconds).
if [[ ! -f "$LABELS" ]]; then
  echo "================ building native 22-d class_cert labels -> ${LABELS} ================"
  python src/build_class_cert_labels.py --out_dir "$(dirname "$LABELS")"
fi

echo "================ Exp 10.1 ceiling | source=${CONCEPT_SOURCE} -> ${OUT} ================"
echo " seeds: ${SEEDS}  | small/large rules: r${RULES_SMALL}/r${RULES_LARGE}  | linear large hidden=${HIDDEN}"

# train_head <classifier> <num_rules> <hidden_dim> <seed>
train_head() {
  local clf="$1" rules="$2" hidden="$3" seed="$4"
  python src/train_cy_subset.py \
      --classifier "$clf" --num_rules "$rules" --hidden_dim "$hidden" \
      --concept_label_source "$CONCEPT_SOURCE" --class_cert_labels_path "$LABELS" \
      --seed "$seed" --out_dir "$OUT"
}

for SEED in $SEEDS; do
  for HEAD in $HEADS; do
    case "$HEAD" in
      linear)
        echo ">>> linear small (22->200) | seed ${SEED}"
        train_head linear "$RULES_SMALL" 0 "$SEED"
        echo ">>> linear large (22->${HIDDEN}->200) | seed ${SEED}"
        train_head linear "$RULES_LARGE" "$HIDDEN" "$SEED"
        ;;
      anfis|dcnfis)
        echo ">>> ${HEAD} small (k=${RULES_SMALL}) | seed ${SEED}"
        train_head "$HEAD" "$RULES_SMALL" 0 "$SEED"
        echo ">>> ${HEAD} large (k=${RULES_LARGE}) | seed ${SEED}"
        train_head "$HEAD" "$RULES_LARGE" 0 "$SEED"
        ;;
      *) echo "ERROR: unknown head '$HEAD'" >&2; exit 1 ;;
    esac
  done
done

echo "================ Exp 10.1 | summary ================"
python src/summarize_exp8.py --exp_dir "$OUT"
echo "================ Exp 10.1 ceiling done -> ${OUT} ================"
