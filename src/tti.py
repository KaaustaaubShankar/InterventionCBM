"""
tti.py — Group-level Test-Time Intervention (TTI) for our sequential CBM.

Reproduces the group-level intervention experiment from Koh et al. (2020),
"Concept Bottleneck Models" (original at ConceptBottleneck/CUB/tti.py),
adapted to our model structure.

Experiment
----------
Sweep ``n_replace`` from 0 to 28 (the number of concept groups).  At each step
we replace the *predicted* values of ``n_replace`` randomly-chosen concept
groups (independently per image) with ground-truth-derived values, run the
frozen Stage-2 head, and record top-1 class accuracy.  We use ``mode=random``
with ``n_trials`` trials per step, keep the *best* trial (to match the paper),
average the curve across seeds, and also report the mean over trials.

Adaptations vs. the original (each is flagged inline with ``# ADAPTATION``):
  1. Intervene in PROBABILITY space.  Stage-2 consumes ``sigmoid(logits)`` in
     [0,1].  Percentiles ptl_5/ptl_95 are computed over predicted probabilities
     (not logits).  An intervened concept k becomes
     ``(1-gt)*ptl_5[k] + gt*ptl_95[k]`` then clamped to [0,1].  The original's
     logit-space percentile remap block (lines ~138-142) is deleted.  A
     ``--hard_intervention`` flag instead sets GT -> 1.0 / 0.0.
  2. Model loading via ``load_state_dict`` on freshly-built architectures
     (mirrors eval_sequential.load_linear / load_anfis), not torch.load(whole).
  3. No logit/sigmoid/relu branching — the sigmoid bottleneck is unconditional
     in our models.
  4. Device-agnostic (cuda if available else cpu); no hard-coded .cuda().
  5. Concept groups remapped onto the 112-concept subset.
  6. Visibility (--invisible_policy): mask the 312-long certainty to 112, then
     handle not-visible concepts (certainty == 1) per policy:
       abstain  — do NOT intervene on not-visible concepts; keep the model's
                  prediction.  This matches the PAPER's stated method ("we only
                  replace a concept value ... if that concept is actually visible
                  in the image").  RECOMMENDED.
       zero     — force not-visible intervened concepts to 0.  This reproduces
                  the original repo's *code* (CUB/tti.py lines ~132-136), which
                  deviates from the paper text.  (--use_invisible is a deprecated
                  alias for this.)
       oracle   — ignore visibility; intervene with the GT value even when not
                  visible.  Optimistic upper reference.
  7. --class_level uses class-majority concept values from train.pkl; otherwise
     per-image GT.  Both flow through the percentile mapping of #1.
  8. No connect_CY (our models have no C->Y residual branch).
  9. Keep ``max`` over trials (paper) but also save the mean over trials.

Multi-seed: accepts a list of Stage-1 and Stage-2 checkpoints (one per seed),
runs the full sweep per seed, and averages the curves.  A single shared Stage-1
checkpoint may be given for all seeds.

Usage:
    python src/tti.py \\
        --stage1_ckpts outputs/exp1/seed_1_anfis_r1/stage1/best_model_1.pth ... \\
        --stage2_ckpts outputs/exp1/seed_1_anfis_r1/stage2_anfis_r1/best_model_1.pth ... \\
        --classifier_kind anfis --num_rules 1 \\
        --mode random --n_trials 5 --invisible_policy abstain --class_level \\
        --data_dir data/class_attr_data_10 --image_root data/CUB_200_2011 \\
        --attributes_txt data/CUB_200_2011/attributes/attributes.txt \\
        --out_dir outputs/tti_anfis_r1
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import sys
sys.path.insert(0, str(Path(__file__).parent))

from model import ConceptClassifier, MLPClassifier, FirstOrderANFISClassifier, DCNFISClassifier, ConceptPredictor
from data import N_CLASSES, N_CONCEPTS, load_data

# ADAPTATION #5: the original recomputes the 112-mask from 312-dim train labels.
# Our pkls already store the masked 112-dim attribute_label, so the mask can't be
# recomputed that way.  We use the canonical 112-attribute index set documented in
# ConceptBottleneck/CUB/generate_new_data.py (1-indexed into the 312 attributes).
CANONICAL_MASK_1IDX = [
    1, 4, 6, 7, 10, 14, 15, 20, 21, 23, 25, 29, 30, 35, 36, 38, 40, 44, 45, 50,
    51, 53, 54, 56, 57, 59, 63, 64, 69, 70, 72, 75, 80, 84, 90, 91, 93, 99, 101,
    106, 110, 111, 116, 117, 119, 125, 126, 131, 132, 134, 145, 149, 151, 152,
    153, 157, 158, 163, 164, 168, 172, 178, 179, 181, 183, 187, 188, 193, 194,
    196, 198, 202, 203, 208, 209, 211, 212, 213, 218, 220, 221, 225, 235, 236,
    238, 239, 240, 242, 243, 244, 249, 253, 254, 259, 260, 262, 268, 274, 277,
    283, 289, 292, 293, 294, 298, 299, 304, 305, 308, 309, 310, 311,
]


# ─────────────────────────────────────────────────────────────────────────────
# Concept groups (Adaptation #5)
# ─────────────────────────────────────────────────────────────────────────────

def build_group_dict(attributes_txt: Path) -> tuple[dict[int, list[int]], np.ndarray]:
    """Build ``group_id -> [concept idx in 0..111]`` and the 0-indexed 112-mask.

    Mirrors the original tti.py lines ~230-257: group the 312 attributes by the
    first 10 characters of their name (prefix grouping of attributes.txt), then
    intersect each group with the 112-concept mask and re-index to 0..111.
    """
    # 0-indexed mask into the 312 attributes.
    mask = np.array([i - 1 for i in CANONICAL_MASK_1IDX], dtype=int)  # ADAPTATION #5
    mask_pos = {orig: pos for pos, orig in enumerate(mask.tolist())}

    # Prefix-group the 312 attributes (original lines ~232-244).
    attr_group_dict: dict[int, list[int]] = {}
    curr = 0
    with open(attributes_txt) as f:
        lines = f.readlines()
    prefix = lines[0].split()[1][:10]
    attr_group_dict[curr] = [0]
    for i, line in enumerate(lines[1:]):
        p = line.split()[1][:10]
        if p != prefix:
            curr += 1
            prefix = p
            attr_group_dict[curr] = [i + 1]
        else:
            attr_group_dict[curr].append(i + 1)

    # Intersect each group with the mask and re-index original idx -> 0..111.
    group_dict: dict[int, list[int]] = {}
    for gid, orig_ids in attr_group_dict.items():
        group_dict[gid] = [mask_pos[o] for o in orig_ids if o in mask_pos]

    # ADAPTATION #5: assert the groups partition exactly the 112 concepts.
    n_groups = len(group_dict)
    covered = sorted(c for ids in group_dict.values() for c in ids)
    assert covered == list(range(N_CONCEPTS)), \
        f"group partition does not cover 0..{N_CONCEPTS - 1}: got {len(covered)} concepts"
    total = sum(len(v) for v in group_dict.values())
    assert total == N_CONCEPTS, f"groups cover {total} concepts, expected {N_CONCEPTS}"
    print(f"Concept groups: {n_groups} slots partition {total} concepts "
          f"({sum(len(v) > 0 for v in group_dict.values())} non-empty).")
    return group_dict, mask


# ─────────────────────────────────────────────────────────────────────────────
# Data helpers (mirrors eval_sequential)
# ─────────────────────────────────────────────────────────────────────────────

def load_test_gt(test_pkl: Path, mask: np.ndarray):
    """Return per-image GT concepts [N,112], class labels [N], and the 112-masked
    certainty [N,112] (Adaptation #6: mask the 312-long certainty to 112)."""
    with open(test_pkl, "rb") as f:
        data = pickle.load(f)
    concepts, labels, certainty = [], [], []
    for rec in data:
        concepts.append(rec["attribute_label"])
        labels.append(rec["class_label"])
        certainty.append(np.array(rec["attribute_certainty"])[mask])  # ADAPTATION #6
    return (
        np.asarray(concepts, dtype=np.float32),
        np.asarray(labels, dtype=np.int64),
        np.asarray(certainty, dtype=np.int64),
    )


def load_instance_gt(test_pkl: Path, regime: str,
                     instance_labels_path: Path) -> np.ndarray:
    """Per-image INSTANCE-level GT concepts [N,112] in test.pkl order.

    Mirrors eval_sequential.load_gt: ``regime`` is "hard" (binary) or "soft"
    (certainty-graded in [0,1]).  Each row is looked up by the record's image id
    so the order matches predict_concepts / load_test_gt exactly.  This is what
    makes interventions regime-appropriate: the soft head is intervened with the
    graded soft GT it was trained against, the hard head with the binary hard GT.
    """
    blob = torch.load(instance_labels_path)
    inst = {int(k): np.asarray(v, dtype=np.float32) for k, v in blob[regime].items()}
    with open(test_pkl, "rb") as f:
        data = pickle.load(f)
    return np.stack([inst[int(rec["id"])] for rec in data]).astype(np.float32)


def class_majority_concepts(train_pkl: Path) -> np.ndarray:
    """Class-level concept values [N_CLASSES, 112] from train.pkl (Adaptation #7).

    Our train attribute_label is already class-collapsed (constant per class), so
    the class-majority value is simply that shared per-class 112-dim vector.
    """
    with open(train_pkl, "rb") as f:
        data = pickle.load(f)
    table = np.zeros((N_CLASSES, N_CONCEPTS), dtype=np.float32)
    seen = [False] * N_CLASSES
    for rec in data:
        c = rec["class_label"]
        if not seen[c]:
            table[c] = np.asarray(rec["attribute_label"], dtype=np.float32)
            seen[c] = True
    assert all(seen), "train.pkl is missing some classes; cannot build class-majority table"
    return table


@torch.no_grad()
def predict_concepts(ckpt: Path, test_pkl: Path, image_root: Path,
                     batch_size: int, num_workers: int,
                     device: torch.device,
                     num_concepts: int = N_CONCEPTS) -> torch.Tensor:
    """Run Stage-1 on test images; return sigmoid concept probabilities [N,K].

    ``num_concepts`` must match the checkpoint's concept-head width (Exp 9: a
    22-output Stage-1 returns the 22-d bottleneck directly, no slicing).
    """
    model = ConceptPredictor(num_concepts=num_concepts, pretrained=False).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    loader = load_data([test_pkl], image_root, batch_size, num_workers=num_workers,
                       shuffle=False, drop_last=False)
    probs = []
    for imgs, _, _ in loader:
        logits = model(imgs.to(device))
        # ADAPTATION #1/#3: sigmoid bottleneck is unconditional; Stage-2 eats probs.
        probs.append(torch.sigmoid(logits).cpu())
    return torch.cat(probs)


# ─────────────────────────────────────────────────────────────────────────────
# Stage-2 loading (Adaptation #2)
# ─────────────────────────────────────────────────────────────────────────────

def load_stage2(ckpt: Path, kind: str, num_rules: int, hidden_dim: int,
                device: torch.device, dcnfis_aggregation: str = "logsumexp") -> nn.Module:
    # ADAPTATION #2: build architecture then load_state_dict (no torch.load(whole)).
    if kind == "linear":
        m: nn.Module = ConceptClassifier(N_CONCEPTS, N_CLASSES)
    elif kind == "mlp":
        m = MLPClassifier(N_CONCEPTS, hidden_dim, N_CLASSES)
    elif kind == "anfis":
        m = FirstOrderANFISClassifier(N_CONCEPTS, N_CLASSES, num_rules=num_rules)
    elif kind == "dcnfis":
        m = DCNFISClassifier(N_CONCEPTS, N_CLASSES, num_rules=num_rules,
                             aggregation=dcnfis_aggregation)
    else:
        raise ValueError(f"unknown classifier_kind: {kind}")
    m.load_state_dict(torch.load(ckpt, map_location=device))
    return m.to(device).eval()


@torch.no_grad()
def top1_acc(model: nn.Module, concepts: torch.Tensor, labels: torch.Tensor,
             device: torch.device, batch_size: int = 512) -> float:
    loader = DataLoader(TensorDataset(concepts, labels),
                        batch_size=batch_size, shuffle=False)
    correct = total = 0
    for c, y in loader:
        c, y = c.to(device), y.to(device)
        correct += (model(c).argmax(1) == y).sum().item()
        total += y.size(0)
    return 100.0 * correct / total


# ─────────────────────────────────────────────────────────────────────────────
# Intervention
# ─────────────────────────────────────────────────────────────────────────────

def build_intervention_values(
    gt_binary: np.ndarray,        # [N,112]  0/1 GT (class- or instance-level)
    certainty: np.ndarray,        # [N,112]  masked certainty (1 == not visible)
    ptl_5: np.ndarray,            # [112]
    ptl_95: np.ndarray,           # [112]
    invisible_policy: str,        # "abstain" | "zero" | "oracle"
    hard_intervention: bool,
) -> np.ndarray:
    """Per-image replacement values [N,112] in probability space (Adaptation #1).

    These are the values an intervened concept is set to.  They depend only on the
    GT/certainty/percentiles, not on which groups are chosen, so we precompute once.

    ADAPTATION #6 (visibility): only the ``zero`` policy alters these values, by
    forcing not-visible concepts to 0 (the original repo's code behavior).  The
    ``abstain`` policy is the paper's method and is handled at MASK time in
    run_seed (not-visible concepts are simply never intervened, so their predicted
    value is kept).  ``oracle`` does nothing special here.
    """
    if hard_intervention:
        # ADAPTATION #1: hard mode sets GT -> 1.0 / 0.0 (still in [0,1] for ANFIS).
        vals = gt_binary.astype(np.float32).copy()
    else:
        # ADAPTATION #1: soft percentile mapping in probability space, then clamp.
        vals = (1.0 - gt_binary) * ptl_5[None, :] + gt_binary * ptl_95[None, :]
        vals = np.clip(vals, 0.0, 1.0).astype(np.float32)

    if invisible_policy == "zero":
        vals[certainty == 1] = 0.0
    return vals


def group_concept_matrix(group_dict: dict[int, list[int]]) -> np.ndarray:
    """Binary membership matrix G [n_groups, 112]: G[g,k]=1 iff concept k in group g."""
    n_groups = len(group_dict)
    G = np.zeros((n_groups, N_CONCEPTS), dtype=np.float32)
    for g in range(n_groups):
        cs = group_dict[g]
        if cs:
            G[g, cs] = 1.0
    return G


def sample_group_mask(n_samples: int, n_replace: int, G: np.ndarray,
                      rng: np.random.Generator) -> np.ndarray:
    """Boolean concept-intervention mask [N,112] (vectorized).

    Each image independently picks ``n_replace`` groups at random (mirrors the
    original's per-image replace_random).  Empty groups contribute no concepts.
    """
    n_groups = G.shape[0]
    if n_replace == 0:
        return np.zeros((n_samples, N_CONCEPTS), dtype=bool)
    # Random per-image group selection via argpartition on random scores.
    scores = rng.random((n_samples, n_groups))
    chosen = np.argpartition(scores, n_replace - 1, axis=1)[:, :n_replace]  # [N,n_replace]
    sel = np.zeros((n_samples, n_groups), dtype=np.float32)
    np.put_along_axis(sel, chosen, 1.0, axis=1)
    return (sel @ G) > 0  # [N,112] boolean concept mask


def run_seed(stage1_ckpt: Path, stage2_ckpt: Path, args,
             group_dict: dict[int, list[int]], mask: np.ndarray,
             device: torch.device) -> tuple[list[float], list[float], float, float]:
    """Run the full n_replace sweep for one seed.

    Returns (max_curve, mean_curve, acc_pred, acc_gt) over n_replace = 0..n_groups.
    """
    model2 = load_stage2(Path(stage2_ckpt), args.classifier_kind, args.num_rules,
                         args.linear_hidden_dim, device,
                         dcnfis_aggregation=getattr(args, "dcnfis_aggregation", "logsumexp"))
    G = group_concept_matrix(group_dict)

    # Stage-1 predicted probabilities.
    pred = predict_concepts(Path(stage1_ckpt), Path(args.data_dir) / "test.pkl",
                            Path(args.image_root), args.batch_size,
                            args.num_workers, device)                # [N,112] torch
    pred_np = pred.numpy()
    n_samples = pred_np.shape[0]

    # GT concepts / labels / certainty.
    gt_concepts, labels, certainty = load_test_gt(
        Path(args.data_dir) / "test.pkl", mask)
    labels_t = torch.from_numpy(labels)

    # Regime-appropriate GT: instance_hard/instance_soft override the pkl's
    # class-level attribute_label so each head is intervened against the same
    # source its Stage-1 was trained on (hard=binary, soft=graded).
    if args.concept_label_source != "class":
        regime = args.concept_label_source.replace("instance_", "")
        gt_concepts = load_instance_gt(
            Path(args.data_dir) / "test.pkl", regime,
            Path(args.instance_labels_path))                         # [N,112]
        gt_binary = gt_concepts                                      # per-image instance GT
    elif args.class_level:
        # ADAPTATION #7: class-level GT (class-majority concept values).
        table = class_majority_concepts(Path(args.data_dir) / "train.pkl")
        gt_binary = table[labels]                                    # [N,112]
    else:
        gt_binary = gt_concepts                                      # [N,112] per-image (class-level labels)

    # ADAPTATION #1: percentiles over predicted PROBABILITIES (not logits).
    ptl_5 = np.percentile(pred_np, 5, axis=0)                        # [112]
    ptl_95 = np.percentile(pred_np, 95, axis=0)                      # [112]

    interv_vals = build_intervention_values(
        gt_binary, certainty, ptl_5, ptl_95,
        args.invisible_policy, args.hard_intervention)              # [N,112]

    # ADAPTATION #6 (abstain): the paper only replaces VISIBLE concepts, leaving
    # not-visible ones at the model's prediction.  Implement by excluding them
    # from the intervention mask below.
    abstain_concepts = (certainty == 1) if args.invisible_policy == "abstain" \
        else np.zeros_like(certainty, dtype=bool)                   # [N,112]

    # Reference endpoints for verification.
    acc_pred = top1_acc(model2, pred, labels_t, device)             # n_replace=0
    acc_gt = top1_acc(model2, torch.from_numpy(gt_concepts), labels_t, device)

    rng = np.random.default_rng(args.seed)
    max_curve, mean_curve = [], []
    for n_replace in range(args.n_groups + 1):
        trial_accs = []
        n_trials = args.n_trials if args.mode == "random" else 1
        for _ in range(n_trials):
            cmask = sample_group_mask(n_samples, n_replace, G, rng)
            cmask = cmask & ~abstain_concepts  # paper: never intervene on not-visible
            interv = np.where(cmask, interv_vals, pred_np).astype(np.float32)
            acc = top1_acc(model2, torch.from_numpy(interv), labels_t, device)
            trial_accs.append(acc)
        # ADAPTATION #9: keep max over trials (paper) and also the mean.
        max_curve.append(max(trial_accs))
        mean_curve.append(float(np.mean(trial_accs)))
        print(f"  n_replace={n_replace:2d}  max={max_curve[-1]:.2f}  "
              f"mean={mean_curve[-1]:.2f}")
    return max_curve, mean_curve, acc_pred, acc_gt


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(args: argparse.Namespace) -> None:
    # ADAPTATION #4: device-agnostic.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # ADAPTATION #6: resolve the visibility policy.  --invisible_policy wins; if
    # it is unset, fall back to the deprecated --use_invisible (=> "zero") or, if
    # neither is given, "oracle" (the historical no-flag behavior: intervene on
    # every selected concept regardless of visibility).
    if args.invisible_policy is None:
        args.invisible_policy = "zero" if args.use_invisible else "oracle"
    print(f"Visibility policy: {args.invisible_policy}\n")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    group_dict, mask = build_group_dict(Path(args.attributes_txt))

    # Pair up stage-1 / stage-2 checkpoints per seed.  Stage-1 may be shared.
    stage2_ckpts = args.stage2_ckpts
    if len(args.stage1_ckpts) == 1:
        stage1_ckpts = args.stage1_ckpts * len(stage2_ckpts)
    else:
        stage1_ckpts = args.stage1_ckpts
    assert len(stage1_ckpts) == len(stage2_ckpts), (
        f"got {len(stage1_ckpts)} stage1 and {len(stage2_ckpts)} stage2 ckpts; "
        "provide one stage1 per seed or a single shared stage1")

    per_seed = []
    for i, (s1, s2) in enumerate(zip(stage1_ckpts, stage2_ckpts)):
        print(f"\n========== seed {i + 1}/{len(stage2_ckpts)} ==========")
        print(f"stage1: {s1}\nstage2: {s2}")
        max_curve, mean_curve, acc_pred, acc_gt = run_seed(
            s1, s2, args, group_dict, mask, device)
        print(f"  [verify] n_replace=0 acc={max_curve[0]:.2f} "
              f"(predicted-concept acc={acc_pred:.2f})")
        print(f"  [verify] n_replace={args.n_groups} acc={max_curve[-1]:.2f} "
              f"(GT-concept upper bound={acc_gt:.2f})")
        per_seed.append({
            "stage1_ckpt": str(s1), "stage2_ckpt": str(s2),
            "max_curve": max_curve, "mean_curve": mean_curve,
            "predicted_concept_acc": acc_pred, "gt_concept_acc": acc_gt,
        })

    # Average curves across seeds.
    n_seeds = len(per_seed)
    avg_max = (np.mean([s["max_curve"] for s in per_seed], axis=0)).tolist()
    avg_mean = (np.mean([s["mean_curve"] for s in per_seed], axis=0)).tolist()
    n_replace_axis = list(range(args.n_groups + 1))

    # results.txt: "n_replace accuracy" (seed-averaged max-over-trials curve).
    lines = "".join(f"{n} {a:.4f}\n" for n, a in zip(n_replace_axis, avg_max))
    (out_dir / "results.txt").write_text(lines)

    summary = {
        "config": {
            "classifier_kind": args.classifier_kind,
            "num_rules": args.num_rules,
            "linear_hidden_dim": args.linear_hidden_dim,
            "mode": args.mode,
            "n_trials": args.n_trials,
            "n_groups": args.n_groups,
            "invisible_policy": args.invisible_policy,
            "use_invisible": args.use_invisible,
            "class_level": args.class_level,
            "concept_label_source": args.concept_label_source,
            "hard_intervention": args.hard_intervention,
            "seed": args.seed,
        },
        "n_replace": n_replace_axis,
        "avg_max_curve": avg_max,
        "avg_mean_curve": avg_mean,
        "per_seed": per_seed,
    }
    (out_dir / "tti_results.json").write_text(json.dumps(summary, indent=2))

    print("\n" + "=" * 50)
    print("Seed-averaged TTI curve (max over trials):")
    print("n_replace  accuracy")
    monotonic = True
    for n, a in zip(n_replace_axis, avg_max):
        print(f"  {n:2d}        {a:.2f}")
        if n > 0 and a < avg_max[n - 1] - 1e-9:
            monotonic = False
    print("=" * 50)
    print(f"Roughly monotonic increasing: {monotonic}")
    print(f"\nSaved {out_dir / 'results.txt'}")
    print(f"Saved {out_dir / 'tti_results.json'}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Group-level Test-Time Intervention")
    p.add_argument("--stage1_ckpts", nargs="+", required=True,
                   help="Stage-1 ConceptPredictor state_dict(s); one per seed or a "
                        "single shared checkpoint")
    p.add_argument("--stage2_ckpts", nargs="+", required=True,
                   help="Stage-2 head state_dict(s), one per seed")
    p.add_argument("--classifier_kind", choices=["linear", "mlp", "anfis", "dcnfis"],
                   default="linear")  # ADAPTATION #2
    p.add_argument("--num_rules", type=int, default=1,
                   help="ANFIS/DCNFIS rules per class (must match checkpoint)")
    p.add_argument("--dcnfis_aggregation", default="logsumexp",
                   choices=["logsumexp", "weighted_avg"],
                   help="Must match how the DCNFIS checkpoint was trained")
    p.add_argument("--linear_hidden_dim", type=int, default=512,
                   help="MLP hidden dim (only used when --classifier_kind mlp)")
    p.add_argument("--mode", choices=["random"], default="random")
    p.add_argument("--n_trials", type=int, default=5)
    p.add_argument("--n_groups", type=int, default=28)
    p.add_argument("--class_level", action="store_true",
                   help="Use class-majority GT (else per-image GT). Ignored when "
                        "--concept_label_source is an instance regime.")  # ADAPTATION #7
    p.add_argument("--concept_label_source", default="class",
                   choices=["class", "instance_hard", "instance_soft"],
                   help="GT concept source for the intervention oracle. Exp 5: "
                        "match the head's regime (hard head -> instance_hard, "
                        "soft head -> instance_soft) so the injected GT is "
                        "in-distribution (binary for hard, graded for soft).")
    p.add_argument("--instance_labels_path",
                   default="data/instance_concepts/instance_labels.pt",
                   help="Per-image instance concept labels (built by "
                        "build_instance_labels.py); used when "
                        "--concept_label_source is an instance regime.")
    p.add_argument("--invisible_policy",
                   choices=["abstain", "zero", "oracle"], default=None,
                   help="How to treat not-visible concepts (certainty==1). "
                        "abstain = paper method, only intervene on visible "
                        "concepts (RECOMMENDED); zero = force not-visible "
                        "intervened concepts to 0 (original repo code behavior); "
                        "oracle = ignore visibility. Default: zero if "
                        "--use_invisible is set, else oracle.")  # ADAPTATION #6
    p.add_argument("--use_invisible", action="store_true",
                   help="DEPRECATED alias for --invisible_policy zero")  # ADAPTATION #6
    p.add_argument("--hard_intervention", action="store_true",
                   help="Set intervened concepts to hard 1.0/0.0 instead of "
                        "percentile values")  # ADAPTATION #1
    p.add_argument("--data_dir", default="data/class_attr_data_10")
    p.add_argument("--image_root", default="data/CUB_200_2011")
    p.add_argument("--attributes_txt",
                   default="data/CUB_200_2011/attributes/attributes.txt")
    p.add_argument("--out_dir", default="outputs/tti")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
