"""
eval_targeted_tti.py — Targeted (model-guided) vs random intervention.

For each test image the model identifies its top-2 competing classes, then
ranks concept groups by how discriminative they are for those two classes.

  ANFIS  — prototype-guided: rank by |μ_top1 − μ_top2| per group
            (learned Gaussian centres encode expected concept values per class)

  Linear — weight-guided:    rank by |w_top1 − w_top2| per group
            (classifier weights encode directional concept importance per class)

  Random — random ordering averaged over --trials trials (baseline)

The key question: does model-guided ordering recover accuracy faster than
random, and does ANFIS's prototype ordering outperform linear's weight ordering?

Usage:
    python src/eval_targeted_tti.py \\
        --stage1_ckpt  outputs/independent/seed_1/stage1/best_model_1.pth \\
        --linear_ckpt  outputs/independent/seed_1/stage2_linear/best_model_1.pth \\
        --anfis_ckpt   outputs/independent/seed_1/stage2_anfis/best_model_1.pth \\
        --data_dir     data/class_attr_data_10 \\
        --image_root   data/CUB_200_2011 \\
        --groups_json  data/concept_groups_28.json \\
        --out_dir      outputs/eval/targeted_tti
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import sys
sys.path.insert(0, str(Path(__file__).parent))

from model import ConceptClassifier, FirstOrderANFISClassifier, ConceptPredictor
from data  import N_CLASSES, N_CONCEPTS, load_data

# ─────────────────────────────────────────────────────────────────────────────
# Attribute index mapping (matches eval_tti.py exactly)
# ─────────────────────────────────────────────────────────────────────────────
SELECTED_ATTR_IDS = [
    1, 4, 6, 7, 10, 14, 15, 20, 21, 23, 25, 29, 30, 35, 36, 38, 40, 44, 45,
    50, 51, 53, 54, 56, 57, 59, 63, 64, 69, 70, 72, 75, 80, 84, 90, 91, 93,
    99, 101, 106, 110, 111, 116, 117, 119, 125, 126, 131, 132, 134, 145, 149,
    151, 152, 153, 157, 158, 163, 164, 168, 172, 178, 179, 181, 183, 187, 188,
    193, 194, 196, 198, 202, 203, 208, 209, 211, 212, 213, 218, 220, 221, 225,
    235, 236, 238, 239, 240, 242, 243, 244, 249, 253, 254, 259, 260, 262, 268,
    274, 277, 283, 289, 292, 293, 294, 298, 299, 304, 305, 308, 309, 310, 311,
]
_RAW_TO_112 = {raw_id: pos for pos, raw_id in enumerate(SELECTED_ATTR_IDS)}


# ─────────────────────────────────────────────────────────────────────────────
# Group loading
# ─────────────────────────────────────────────────────────────────────────────

def load_concept_groups(json_path: Path) -> list[list[int]]:
    """Load concept_groups_28.json → list of groups as 0-indexed 112-dim positions."""
    with open(json_path) as f:
        raw: dict[str, list[int]] = json.load(f)
    groups = []
    for key in sorted(raw.keys(), key=int):
        mapped = [_RAW_TO_112[r] for r in raw[key] if r in _RAW_TO_112]
        groups.append(mapped)
    return groups


# ─────────────────────────────────────────────────────────────────────────────
# Data helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_gt(pkl_paths: list[Path]) -> tuple[torch.Tensor, torch.Tensor]:
    concepts, labels = [], []
    for p in pkl_paths:
        with open(p, "rb") as f:
            data = pickle.load(f)
        for rec in data:
            concepts.append(rec["attribute_label"])
            labels.append(rec["class_label"])
    return (
        torch.tensor(concepts, dtype=torch.float32),
        torch.tensor(labels,   dtype=torch.long),
    )


@torch.no_grad()
def predict_concepts(
    ckpt: Path,
    pkl_paths: list[Path],
    image_root: Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> torch.Tensor:
    """Run Stage-1 on test images, return sigmoid concept probs [N, 112]."""
    model = ConceptPredictor(num_concepts=N_CONCEPTS, pretrained=False).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    loader = load_data(pkl_paths, image_root, batch_size, num_workers=num_workers)
    all_c = []
    for imgs, ys, _ in loader:
        logits = model(imgs.to(device))
        all_c.append(torch.sigmoid(logits).cpu())
    return torch.cat(all_c)


# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────

def load_linear(ckpt: Path, device: torch.device) -> ConceptClassifier:
    m = ConceptClassifier(N_CONCEPTS, N_CLASSES).to(device)
    m.load_state_dict(torch.load(ckpt, map_location=device))
    return m


def load_anfis(ckpt: Path, num_rules: int, device: torch.device) -> FirstOrderANFISClassifier:
    m = FirstOrderANFISClassifier(N_CONCEPTS, N_CLASSES, num_rules=num_rules).to(device)
    m.load_state_dict(torch.load(ckpt, map_location=device))
    return m


# ─────────────────────────────────────────────────────────────────────────────
# Per-sample group ordering strategies
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def anfis_ordering(
    model: FirstOrderANFISClassifier,
    pred_concepts: torch.Tensor,   # (N, M)
    groups: list[list[int]],
    device: torch.device,
    batch_size: int = 512,
) -> torch.Tensor:
    """
    For each sample, rank groups by |μ_top1 − μ_top2| (prototype disagreement).

    Intuition: the groups where the two competing classes' prototypes disagree
    most are the ones a human correction would be most diagnostic — the model
    is literally saying "this is the concept region I'm confused about."

    Returns: (N, G) int64 tensor of group indices, sorted most-diagnostic first.
    """
    model.eval()
    N = pred_concepts.shape[0]
    G = len(groups)

    # Collect top-2 predicted classes for each sample
    top2_list = []
    for i in range(0, N, batch_size):
        c = pred_concepts[i:i + batch_size].to(device)
        logits = model(c)                            # (B, C)
        top2_list.append(logits.topk(2, dim=-1).indices.cpu())
    top2 = torch.cat(top2_list, dim=0)               # (N, 2)

    # Prototype centres: rule_centers is (C, R, M) — use first rule
    centers = model.rule_centers[:, 0, :].detach().cpu()  # (C, M)

    c1_idx = top2[:, 0]                              # (N,)
    c2_idx = top2[:, 1]
    mu1 = centers[c1_idx]                            # (N, M)
    mu2 = centers[c2_idx]
    disagreement = (mu1 - mu2).abs()                 # (N, M)

    # Aggregate to group level: mean disagreement within each group
    group_scores = torch.zeros(N, G)
    for g, idxs in enumerate(groups):
        if idxs:
            group_scores[:, g] = disagreement[:, idxs].mean(dim=-1)

    # Sort descending: most disagreement → intervene first
    return group_scores.argsort(dim=-1, descending=True)  # (N, G)


@torch.no_grad()
def linear_ordering(
    model: ConceptClassifier,
    pred_concepts: torch.Tensor,   # (N, M)
    groups: list[list[int]],
    device: torch.device,
    batch_size: int = 512,
) -> torch.Tensor:
    """
    For each sample, rank groups by |w_top1 − w_top2| (weight disagreement).

    Intuition: the groups where the two competing classes have the most
    different weights are the ones that most influence which class wins.

    Returns: (N, G) int64 tensor of group indices, sorted most-diagnostic first.
    """
    model.eval()
    N = pred_concepts.shape[0]
    G = len(groups)

    # Top-2 predicted classes
    top2_list = []
    for i in range(0, N, batch_size):
        c = pred_concepts[i:i + batch_size].to(device)
        logits = model(c)
        top2_list.append(logits.topk(2, dim=-1).indices.cpu())
    top2 = torch.cat(top2_list, dim=0)               # (N, 2)

    # Classifier weights: (C, M)
    weights = model.classifier.weight.detach().cpu()

    c1_idx = top2[:, 0]
    c2_idx = top2[:, 1]
    w1 = weights[c1_idx]                             # (N, M)
    w2 = weights[c2_idx]
    disagreement = (w1 - w2).abs()                   # (N, M)

    # Aggregate to group level
    group_scores = torch.zeros(N, G)
    for g, idxs in enumerate(groups):
        if idxs:
            group_scores[:, g] = disagreement[:, idxs].mean(dim=-1)

    return group_scores.argsort(dim=-1, descending=True)  # (N, G)


def random_ordering(
    N: int,
    G: int,
    seed: int,
) -> torch.Tensor:
    """Single random permutation applied to all samples (one trial)."""
    rng = torch.Generator()
    rng.manual_seed(seed)
    perm = torch.randperm(G, generator=rng)
    return perm.unsqueeze(0).expand(N, -1)            # (N, G)


# ─────────────────────────────────────────────────────────────────────────────
# Incremental intervention sweep
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def sweep(
    model: nn.Module,
    pred_concepts: torch.Tensor,   # (N, M)
    gt_concepts: torch.Tensor,     # (N, M)
    labels: torch.Tensor,          # (N,)
    groups: list[list[int]],
    ordering: torch.Tensor,        # (N, G) — per-sample group ordering
    device: torch.device,
    batch_size: int = 512,
) -> list[float]:
    """
    Sweep 0 → G interventions using the given per-sample ordering.
    Incrementally applies groups so each step only touches the new group.
    Returns list of accuracy (%) at each step (length G+1).
    """
    model.eval()
    N, G = ordering.shape
    intervened = pred_concepts.clone()  # will be updated in-place per step

    def accuracy(c_tensor: torch.Tensor) -> float:
        loader = DataLoader(TensorDataset(c_tensor, labels),
                            batch_size=batch_size, shuffle=False)
        correct = total = 0
        for c, y in loader:
            c, y = c.to(device), y.to(device)
            correct += (model(c).argmax(1) == y).sum().item()
            total   += y.size(0)
        return 100.0 * correct / total

    accs = [accuracy(intervened)]   # k=0: no intervention

    for k in range(G):
        # For each sample, replace the k-th group in its ordering with GT
        group_at_k = ordering[:, k]  # (N,) — which group each sample gets next
        for i in range(N):
            g = group_at_k[i].item()
            if groups[g]:
                intervened[i, groups[g]] = gt_concepts[i, groups[g]]
        accs.append(accuracy(intervened))

    return accs


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(args: argparse.Namespace) -> None:
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Concept groups ────────────────────────────────────────────────────────
    groups = load_concept_groups(Path(args.groups_json))
    active_groups = [g for g in groups if g]
    G = len(groups)
    print(f"Groups: {G} total, {len(active_groups)} non-empty, "
          f"{sum(len(g) for g in active_groups)} concepts covered")

    # ── Data ──────────────────────────────────────────────────────────────────
    data_dir = Path(args.data_dir)
    print("Loading GT test concepts…")
    gt_concepts, labels = load_gt([data_dir / "test.pkl"])
    N = gt_concepts.shape[0]
    print(f"  {N} test samples")

    if args.stage1_ckpt:
        print("Running Stage-1 inference…")
        pred_concepts = predict_concepts(
            Path(args.stage1_ckpt), [data_dir / "test.pkl"],
            Path(args.image_root), args.batch_size, args.num_workers, device,
        )
    else:
        print("No --stage1_ckpt provided — using GT concepts as starting point")
        pred_concepts = gt_concepts.clone()

    # ── Load models ───────────────────────────────────────────────────────────
    linear_model = anfis_model = None
    if args.linear_ckpt:
        print(f"Loading linear C→Y: {args.linear_ckpt}")
        linear_model = load_linear(Path(args.linear_ckpt), device)
    if args.anfis_ckpt:
        print(f"Loading ANFIS  C→Y: {args.anfis_ckpt}")
        anfis_model = load_anfis(Path(args.anfis_ckpt), args.num_rules, device)
    if linear_model is None and anfis_model is None:
        raise ValueError("Provide at least one of --linear_ckpt / --anfis_ckpt")

    # ── Compute per-sample orderings ─────────────────────────────────────────
    print("\nComputing per-sample group orderings…")
    orderings: dict[str, torch.Tensor] = {}

    if anfis_model is not None:
        print("  ANFIS prototype-guided ordering…")
        orderings["ANFIS_targeted"] = anfis_ordering(
            anfis_model, pred_concepts, groups, device, args.batch_size
        )
    if linear_model is not None:
        print("  Linear weight-guided ordering…")
        orderings["Linear_targeted"] = linear_ordering(
            linear_model, pred_concepts, groups, device, args.batch_size
        )

    # ── Intervention sweeps ───────────────────────────────────────────────────
    results: dict[str, dict] = {}

    # --- Targeted sweeps ---
    for name, ordering in orderings.items():
        model_name = name.split("_")[0]
        model = anfis_model if model_name == "ANFIS" else linear_model
        print(f"\n[{name}] Targeted intervention sweep…")
        curve = sweep(model, pred_concepts, gt_concepts, labels,
                      groups, ordering, device, args.batch_size)
        results[name] = {"means": curve, "stds": [0.0] * len(curve)}
        print(f"  0 groups: {curve[0]:.2f}%  |  {G} groups: {curve[-1]:.2f}%  "
              f"|  gain: +{curve[-1]-curve[0]:.2f}pp")

    # --- Random baseline (averaged over trials) ---
    for model_name, model in [("Linear", linear_model), ("ANFIS", anfis_model)]:
        if model is None:
            continue
        key = f"{model_name}_random"
        print(f"\n[{key}] Random baseline ({args.trials} trials)…")
        all_curves = []
        for t in range(args.trials):
            ordering = random_ordering(N, G, seed=t)
            curve = sweep(model, pred_concepts.clone(), gt_concepts, labels,
                          groups, ordering, device, args.batch_size)
            all_curves.append(curve)
        arr = np.array(all_curves)
        results[key] = {
            "means": arr.mean(axis=0).tolist(),
            "stds":  arr.std(axis=0).tolist(),
        }
        m, s = results[key]["means"], results[key]["stds"]
        print(f"  0 groups: {m[0]:.2f}%  |  {G} groups: {m[-1]:.2f}%  "
              f"|  gain: +{m[-1]-m[0]:.2f}pp")

    # ── Save CSV ──────────────────────────────────────────────────────────────
    csv_path = out_dir / "targeted_tti_results.csv"
    all_keys = list(results.keys())
    fieldnames = ["n_groups"] + [f"{k}_mean" for k in all_keys] + [f"{k}_std" for k in all_keys]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames)
        w.writeheader()
        for k in range(G + 1):
            row = {"n_groups": k}
            for key in all_keys:
                row[f"{key}_mean"] = results[key]["means"][k]
                row[f"{key}_std"]  = results[key]["stds"][k]
            w.writerow(row)
    print(f"\nSaved {csv_path}")

    # ── Summary table ─────────────────────────────────────────────────────────
    print("\n── Gain at 5 / 10 / 28 group interventions ──")
    header = f"{'Strategy':<22}  {'0g':>6}  {'5g':>6}  {'10g':>6}  {'28g':>6}  {'gain':>7}"
    print(header)
    print("-" * len(header))
    for key in all_keys:
        m = results[key]["means"]
        print(f"{key:<22}  {m[0]:6.2f}  {m[5]:6.2f}  {m[10]:6.2f}  {m[-1]:6.2f}  "
              f"{m[-1]-m[0]:+7.2f}pp")

    # ── Plot ──────────────────────────────────────────────────────────────────
    try:
        import matplotlib.pyplot as plt

        # Color and style per strategy
        style_map = {
            "ANFIS_targeted":  dict(color="#3a7ebf", linestyle="-",  label="ANFIS (prototype-guided)"),
            "ANFIS_random":    dict(color="#3a7ebf", linestyle="--", label="ANFIS (random)"),
            "Linear_targeted": dict(color="#e07b39", linestyle="-",  label="Linear (weight-guided)"),
            "Linear_random":   dict(color="#e07b39", linestyle="--", label="Linear (random)"),
        }

        x = list(range(G + 1))
        fig, ax = plt.subplots(figsize=(9, 5))

        for key in all_keys:
            if key not in style_map:
                continue
            m = np.array(results[key]["means"])
            s = np.array(results[key]["stds"])
            st = style_map[key]
            ax.plot(x, m, linewidth=2, **{k: v for k, v in st.items()})
            if s.max() > 0:
                ax.fill_between(x, m - s, m + s, alpha=0.12,
                                color=st["color"])

        ax.set_xlabel("Number of concept groups intervened", fontsize=12)
        ax.set_ylabel("Test accuracy (%)", fontsize=12)
        ax.set_title("Targeted vs Random Intervention: Prototype-Guided (ANFIS) vs Weight-Guided (Linear)",
                     fontsize=12)
        ax.legend(fontsize=10, loc="lower right")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.set_xlim(0, G)
        ax.set_ylim(bottom=0)

        plot_path = out_dir / "targeted_tti_curve.png"
        fig.tight_layout()
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        print(f"Saved {plot_path}")
        plt.close(fig)

    except ImportError:
        print("matplotlib not available — skipping plot")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Targeted vs random TTI evaluation")
    p.add_argument("--stage1_ckpt",  default="",
                   help="Stage-1 ConceptPredictor checkpoint (omit to use GT concepts)")
    p.add_argument("--linear_ckpt",  default="",
                   help="Trained ConceptClassifier (linear) state_dict")
    p.add_argument("--anfis_ckpt",   default="",
                   help="Trained FirstOrderANFISClassifier state_dict")
    p.add_argument("--num_rules",    type=int, default=1,
                   help="ANFIS rules per class (must match checkpoint)")
    p.add_argument("--data_dir",     default="data/class_attr_data_10")
    p.add_argument("--image_root",   default="data/CUB_200_2011")
    p.add_argument("--groups_json",  default="data/concept_groups_28.json")
    p.add_argument("--out_dir",      default="outputs/eval/targeted_tti")
    p.add_argument("--batch_size",   type=int, default=64)
    p.add_argument("--num_workers",  type=int, default=4)
    p.add_argument("--trials",       type=int, default=5,
                   help="Random baseline trials for mean/std")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
