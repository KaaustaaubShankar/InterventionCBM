# Task: Implement Test-Time Intervention (TTI) for our sequential CBM

Write a new script `src/tti.py` that reproduces the group-level Test-Time Intervention
experiment from Koh et al. (2020) "Concept Bottleneck Models", adapted to **our** model
structure. The reference implementation lives at
`ConceptBottleneck/CUB/tti.py` — read it to understand the algorithm, but do NOT copy it
verbatim; it operates in logit space and loads whole pickled models, neither of which
matches our codebase.

## Read these first
- `ConceptBottleneck/CUB/tti.py` — original TTI (the algorithm to mirror).
- `src/model.py` — our architectures: `ConceptPredictor`, `ConceptClassifier`,
  `MLPClassifier`, `FirstOrderANFISClassifier`, `JointCBM`.
- `src/eval_sequential.py` — copy its loading/inference patterns (`predict_concepts`,
  `load_gt`, `load_linear`, `load_anfis`, device handling, CLI style). Reuse these helpers.
- `src/data.py` — `N_CLASSES (200)`, `N_CONCEPTS (112)`, `load_data`.

## Our model structure (key facts)
- Stage 1 `ConceptPredictor(num_concepts=112, pretrained=False)` → in eval returns
  `concept_logits [B,112]`. We apply `torch.sigmoid` to get **concept probabilities in
  [0,1]**. Checkpoints are `state_dict`s, loaded with `load_state_dict`.
- Stage 2 heads all consume **probabilities in [0,1]**, NOT logits:
  - `ConceptClassifier(112, 200)` — plain linear.
  - `MLPClassifier(112, hidden_dim, 200)` — large linear (hidden_dim=512).
  - `FirstOrderANFISClassifier(112, 200, num_rules)` — Gaussian memberships defined ONLY
    over [0,1]; out-of-range inputs break it. Intervened values MUST stay in [0,1].
- Data pkls (`data/class_attr_data_10/{train,test}.pkl`): each record has
  `class_label`, `attribute_label` (length **112**, already the masked subset),
  `attribute_certainty` (length **312**, the raw/unmasked certainties).
- `data/concept_groups_28.json` exists but is **312-indexed** (its indices sum to 312),
  so it must be remapped onto the 112 concept subset before use.

## What to build

Sweep `n_replace` from 0 to 28 (number of concept groups). At each step, replace the
predicted values of randomly chosen groups with ground-truth-derived values, run Stage 2,
and record top-1 class accuracy. Random mode, `n_trials=5`, keep the best trial; average
the resulting curve across seeds. Write `n_replace  accuracy` rows to `results.txt` in the
output dir (and also save a JSON with both max-over-trials and mean-over-trials curves).

### Required adaptations (implement all, and add a short comment at each one noting it
differs from the original):

1. **Intervene in probability space.** Feed `sigmoid(concept_logits)` to Stage 2. Compute
   per-concept percentiles `ptl_5[k]`, `ptl_95[k]` over the predicted **probabilities**
   (not logits). Replace an intervened concept k with
   `(1 - gt) * ptl_5[k] + gt * ptl_95[k]`, then `clamp(0,1)`. DELETE the original's
   logit-percentile remap block (lines ~138–142). Also support a `--hard_intervention`
   flag that instead sets GT → 1.0 / 0.0, for comparison.

2. **Model loading.** Instantiate architecture then `load_state_dict` (see
   `eval_sequential.load_linear` / `load_anfis`). Do not use `torch.load(whole_model)`.
   Add CLI args `--classifier_kind {linear,mlp,anfis}`, `--num_rules`, `--linear_hidden_dim`
   so the correct Stage-2 head is built.

3. **Drop logit/sigmoid/relu flags.** Sigmoid at the bottleneck is unconditional in our
   models; remove `-bottleneck`, `-use_sigmoid`, `-use_relu` branching.

4. **Device-agnostic.** `device = "cuda" if torch.cuda.is_available() else "cpu"`. No
   hard-coded `.cuda()`.

5. **Remap concept groups to the 112 subset.** Build `group_id -> [concept idx in 0..111]`.
   Reconstruct the masking/grouping the same way the original does (tti.py lines ~230–257,
   prefix-grouping of `attributes.txt` + the >=10-classes mask), then re-index to 0..111.
   You may use `data/concept_groups_28.json` only if you correctly intersect it with the
   112-mask. **Assert the 28 groups partition exactly 112 concepts.**

6. **Visibility (`--use_invisible`).** `attribute_certainty` is 312-long; mask it to 112
   first (mirror original line ~220). For intervened concepts marked not-visible
   (certainty == 1), set the value to 0 (absent) after the replacement step.

7. **Class-level vs instance-level (`--class_level`).** With `--class_level`, replace using
   the class-majority concept value computed from `train.pkl` (our `attribute_label` is
   already 112-dim, so no masking needed there). Without it, use the per-image GT
   `attribute_label`. Map the resulting 0/1 through the percentile mapping from #1.

8. **Drop `connect_CY`.** Our models have no auxiliary C→Y residual branch; remove it.

9. **Trial aggregation.** Keep `max` over `n_trials` to match the paper, but ALSO compute
   and save the mean over trials.

### Multi-seed CLI
Mirror the original's multi-model behavior: accept lists of stage-1 and stage-2 checkpoints
(one per seed), run the full sweep per seed, average the curves. Example interface:

```
python src/tti.py \
  --stage1_ckpts outputs/exp1/seed_1_anfis_r1/stage1/best_model_1.pth ... (seeds 1,2,3) \
  --stage2_ckpts outputs/exp1/seed_1_anfis_r1/stage2_anfis_r1/best_model_1.pth ... \
  --classifier_kind anfis --num_rules 1 \
  --mode random --n_trials 5 --use_invisible --class_level \
  --data_dir data/class_attr_data_10 --image_root data/CUB_200_2011 \
  --attributes_txt data/CUB_200_2011/attributes/attributes.txt \
  --out_dir outputs/tti_anfis_r1
```
(Stage-1 checkpoint may be shared across seeds depending on how they were trained — handle
either a single shared stage1 ckpt or one per seed.)

## Verification (do this before declaring done)
- Assert group partition == 112 concepts.
- Run the sweep on at least one real seed and confirm:
  - `n_replace = 0` accuracy matches that seed's predicted-concept accuracy from
    `eval_sequential.py` (within ~0.1%).
  - `n_replace = 28` accuracy approaches the GT-concept upper bound from
    `eval_sequential.py`.
  If either endpoint is off, the grouping or percentile mapping is wrong — fix it.
- Print the full curve and confirm it is (roughly) monotonically increasing.

Keep the code style and helper structure consistent with `eval_sequential.py`. Add a module
docstring summarizing the experiment and the adaptations above.
