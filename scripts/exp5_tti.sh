#!/usr/bin/env bash
# Experiment 5 — Test-Time Intervention (TTI) sweep for the instance-level heads.
#
# Compares how the three C->Y heads RESPOND to interventions, separately in each
# instance regime, using the regime-matched GT as the intervention oracle:
#
#   large linear (112->512->200 MLP)      --classifier_kind mlp   --linear_hidden_dim 512
#   ANFIS  (k=4 rules)                    --classifier_kind anfis --num_rules 4
#   DCNFIS (k=4 rules, log-space firing)  --classifier_kind dcnfis --num_rules 4
#
# "Use instance_soft / instance_hard appropriately" means: each head is
# intervened against the SAME source its Stage-1 was trained on, so the injected
# ground-truth concept is in-distribution for that head —
#     hard regime -> --concept_label_source instance_hard  (binary 0/1 GT)
#     soft regime -> --concept_label_source instance_soft  (graded [0,1] GT)
# With --hard_intervention the oracle value injected IS that regime GT directly
# (binary for hard, graded certainty for soft), not a class-level percentile remap.
#
# Visibility policy (paper method = abstain): only intervene on VISIBLE concepts,
# keep the model's prediction for not-visible ones. Override with POLICIES=...
#
# Prerequisite — the Stage-1 + all three Stage-2 heads must exist per regime
# (from exp5.sh, exp5_large_linear.sh, and the DCNFIS training command):
#   python src/train_sequential.py --classifier dcnfis --num_rules 4 --seed 1 \
#       --skip_stage1 --stage1_ckpt outputs/exp5/<regime>/seed_1_linear/stage1/best_model_1.pth \
#       --log_dir outputs/exp5/<regime>
#
# Outputs:
#   outputs/exp5/<regime>/tti/<policy>/<head>/{tti_results.json,results.txt}
set -euo pipefail

SEED="${SEED:-1}"
NUM_RULES="${NUM_RULES:-4}"
HIDDEN="${HIDDEN:-512}"
N_TRIALS="${N_TRIALS:-5}"
REGIMES="${REGIMES:-hard soft}"
POLICIES="${POLICIES:-abstain}"
# Intervention oracle: "raw" injects the regime GT directly (--hard_intervention,
# recommended here); "percentile" uses the paper's predicted-percentile remap.
INTERV="${INTERV:-raw}"

interv_flag=""
[[ "$INTERV" == "raw" ]] && interv_flag="--hard_intervention"

require() {
  if [[ ! -f "$1" ]]; then
    echo "ERROR: missing checkpoint: $1" >&2
    echo "       Train the heads for this regime first (see header)." >&2
    exit 1
  fi
}

for REGIME in $REGIMES; do
  SRC="instance_${REGIME}"
  LOG="outputs/exp5/${REGIME}"
  STAGE1="${LOG}/seed_${SEED}_linear/stage1/best_model_${SEED}.pth"
  require "$STAGE1"

  # head_name | stage2_ckpt | classifier flags...
  run_head() {
    local name="$1"; shift
    local stage2="$1"; shift
    require "$stage2"
    for POLICY in $POLICIES; do
      echo "================ Exp5 TTI | regime=${REGIME} | ${name} | policy=${POLICY} | interv=${INTERV} ================"
      python src/tti.py \
        --stage1_ckpts "$STAGE1" \
        --stage2_ckpts "$stage2" \
        "$@" \
        --concept_label_source "$SRC" \
        $interv_flag \
        --mode random --n_trials "$N_TRIALS" \
        --invisible_policy "$POLICY" \
        --seed "$SEED" \
        --out_dir "${LOG}/tti/${POLICY}/${name}"
    done
  }

  run_head large_linear_h${HIDDEN} \
    "${LOG}/seed_${SEED}_linear_h${HIDDEN}/stage2_linear_h${HIDDEN}/best_model_${SEED}.pth" \
    --classifier_kind mlp --linear_hidden_dim "$HIDDEN"

  run_head anfis_r${NUM_RULES} \
    "${LOG}/seed_${SEED}_anfis_r${NUM_RULES}/stage2_anfis_r${NUM_RULES}/best_model_${SEED}.pth" \
    --classifier_kind anfis --num_rules "$NUM_RULES"

  run_head dcnfis_r${NUM_RULES} \
    "${LOG}/seed_${SEED}_dcnfis_r${NUM_RULES}/stage2_dcnfis_r${NUM_RULES}/best_model_${SEED}.pth" \
    --classifier_kind dcnfis --num_rules "$NUM_RULES"
done
