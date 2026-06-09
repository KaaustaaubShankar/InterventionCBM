"""
eval_tti.py — Test-Time Intervention (TTI) curve: linear vs ANFIS C→Y.

Loads predicted concepts from a trained Stage-1 ConceptPredictor (or uses GT
concepts as a ceiling), then sweeps the number of intervened concept groups
from 0 → 28, randomly replacing predicted values with ground-truth values for
the selected groups.  Accuracy is averaged over --trials random orderings.

Concept groups come from data/concept_groups_28.json (1-indexed over all 312
raw CUB attributes).  The script maps these down to our 112 selected attributes
using the known selection mask from the original CBM paper.

Usage:
    # predicted concepts (realistic TTI)
    python src/eval_tti.py \\
        --stage1_ckpt  outputs/independent/seed_1/stage1/best_model_1.pth \\
        --linear_ckpt  outputs/independent/seed_1/stage2/best_model_1.pth \\
        --anfis_ckpt   outputs/independent/seed_1/stage2/best_model_1.pth \\
        --concept_source predicted

    # GT concepts (upper bound — how much intervening can help)
    python src/eval_tti.py --concept_source gt \\
        --linear_ckpt ... --anfis_ckpt ...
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
# The 112 attribute indices selected from the full 312 (1-indexed, from the
# original CBM paper / generate_new_data.py).  Position i in this list
# corresponds to concept dimension i in our 112-dim concept vector.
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
# map raw 1-indexed ID → position in 112-dim vector
_RAW_TO_112 = {raw_id: pos for pos, raw_id in enumerate(SELECTED_ATTR_IDS)}


# ─────────────────────────────────────────────────────────────────────────────
# Group mapping
# ─────────────────────────────────────────────────────────────────────────────

def load_concept_groups(json_path: Path) -> list[list[int]]:
    """Load concept_groups_28.json and return a list of 28 groups.

    Each group is a list of 0-indexed positions into the 112-dim concept vector.
    Groups that have no overlap with the selected 112 are kept as empty lists
    (they contribute nothing when intervened on).
    """
    with open(json_path) as f:
        raw: dict[str, list[int]] = json.load(f)

    groups = []
    for key in sorted(raw.keys(), key=int):
        raw_ids = raw[key]                                      # 1-indexed over 312
        mapped  = [_RAW_TO_112[r] for r in raw_ids if r in _RAW_TO_112]
        groups.append(mapped)
    return groups


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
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
) -> tuple[torch.Tensor, torch.Tensor]:
    model = ConceptPredictor(num_concepts=N_CONCEPTS, pretrained=False).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    loader = load_data(pkl_paths, image_root, batch_size, num_workers=num_workers)
    all_c, all_y = [], []
    for imgs, ys, _ in loader:
        logits = model(imgs.to(device))
        all_c.append(torch.sigmoid(logits).cpu())
        all_y.append(ys)
    return torch.cat(all_c), torch.cat(all_y)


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
# TTI evaluation
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(
    model: nn.Module,
    concepts: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    batch_size: int = 512,
) -> float:
    model.eval()
    loader = DataLoader(TensorDataset(concepts, labels),
                        batch_size=batch_size, shuffle=False)
    correct = total = 0
    for c, y in loader:
        c, y = c.to(device), y.to(device)
        correct += (model(c).argmax(1) == y).sum().item()
        total   += y.size(0)
    return 100.0 * correct / total


def intervene(
    predicted: torch.Tensor,   # (N, 112) — model predictions
    gt:        torch.Tensor,   # (N, 112) — ground truth
    groups:    list[list[int]],
    n_groups:  int,
    rng:       random.Random,
) -> torch.Tensor:
    """Return a copy of predicted with n_groups randomly chosen groups replaced by GT."""
    chosen = rng.sample(range(len(groups)), n_groups)
    intervened = predicted.clone()
    for g in chosen:
        if groups[g]:
            intervened[:, groups[g]] = gt[:, groups[g]]
    return intervened


def tti_curve(
    model:     nn.Module,
    predicted: torch.Tensor,
    gt:        torch.Tensor,
    groups:    list[list[int]],
    trials:    int,
    device:    torch.device,
) -> tuple[list[float], list[float]]:
    """Sweep interventions from 0 → len(groups) groups.

    Returns (means, stds) of accuracy at each step, averaged over `trials`
    random group orderings.
    """
    n_groups = len(groups)
    # filter out empty groups (no selected concepts)
    active_groups = [g for g in groups if g]
    n_active = len(active_groups)

    means, stds = [], []
    for k in range(n_groups + 1):
        accs = []
        for t in range(trials):
            rng = random.Random(t)
            if k == 0:
                concepts_k = predicted
            else:
                # intervene on k groups chosen from active groups
                k_eff = min(k, n_active)
                concepts_k = intervene(predicted, gt, active_groups, k_eff, rng)
            accs.append(evaluate(model, concepts_k, gt_labels, device))
        means.append(float(np.mean(accs)))
        stds.append(float(np.std(accs)))
    return means, stds


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

gt_labels: torch.Tensor   # module-level so intervene() can access labels


def main(args: argparse.Namespace) -> None:
    global gt_labels
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Concept groups ────────────────────────────────────────────────────────
    groups = load_concept_groups(Path(args.groups_json))
    active = [g for g in groups if g]
    print(f"Concept groups: {len(groups)} total, {len(active)} with selected concepts")
    total_covered = sum(len(g) for g in active)
    print(f"Concepts covered by groups: {total_covered} / {N_CONCEPTS}")

    # ── Load GT test concepts ─────────────────────────────────────────────────
    data_dir = Path(args.data_dir)
    print("Loading ground-truth test concepts…")
    gt_concepts, gt_labels = load_gt([data_dir / "test.pkl"])
    print(f"  {gt_concepts.shape[0]} test samples")

    # ── Load predicted concepts ───────────────────────────────────────────────
    if args.concept_source == "predicted":
        assert args.stage1_ckpt, "--stage1_ckpt required with --concept_source predicted"
        print("Running Stage-1 inference on test set…")
        pred_concepts, _ = predict_concepts(
            Path(args.stage1_ckpt), [data_dir / "test.pkl"],
            Path(args.image_root), args.batch_size, args.num_workers, device,
        )
    else:
        print("Using ground-truth concepts as starting point (oracle TTI)")
        pred_concepts = gt_concepts.clone()

    # ── Load C→Y models ───────────────────────────────────────────────────────
    models: dict[str, nn.Module] = {}
    if args.linear_ckpt:
        print(f"Loading linear  C→Y: {args.linear_ckpt}")
        models["Linear"] = load_linear(Path(args.linear_ckpt), device)
    if args.anfis_ckpt:
        print(f"Loading ANFIS   C→Y: {args.anfis_ckpt}")
        models["ANFIS"] = load_anfis(Path(args.anfis_ckpt), args.num_rules, device)
    if not models:
        raise ValueError("Provide at least one of --linear_ckpt / --anfis_ckpt")

    # ── TTI sweep ─────────────────────────────────────────────────────────────
    n_steps = len(groups) + 1   # 0 … 28 interventions
    results: dict[str, dict] = {}

    for name, model in models.items():
        print(f"\n[{name}] TTI sweep (0 → {len(groups)} groups, {args.trials} trials each)…")
        means, stds = tti_curve(model, pred_concepts, gt_concepts,
                                groups, args.trials, device)
        results[name] = {"means": means, "stds": stds}
        print(f"  0 groups:  {means[0]:.2f}%")
        print(f"  {len(groups)} groups: {means[-1]:.2f}%")
        print(f"  gain:      +{means[-1]-means[0]:.2f}pp")

    # ── Save CSV ──────────────────────────────────────────────────────────────
    csv_path = out_dir / "tti_results.csv"
    fieldnames = ["n_groups_intervened"] + \
                 [f"{n}_mean" for n in models] + \
                 [f"{n}_std"  for n in models]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames)
        w.writeheader()
        for k in range(n_steps):
            row = {"n_groups_intervened": k}
            for name in models:
                row[f"{name}_mean"] = results[name]["means"][k]
                row[f"{name}_std"]  = results[name]["stds"][k]
            w.writerow(row)
    print(f"\nSaved {csv_path}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    try:
        import matplotlib.pyplot as plt

        colors = {"Linear": "#e07b39", "ANFIS": "#3a7ebf"}
        fig, ax = plt.subplots(figsize=(8, 5))
        xs = list(range(n_steps))

        for name in models:
            m = np.array(results[name]["means"])
            s = np.array(results[name]["stds"])
            c = colors.get(name, "gray")
            ax.plot(xs, m, marker="o", markersize=4, label=name, color=c, linewidth=2)
            ax.fill_between(xs, m - s, m + s, alpha=0.15, color=c)

        ax.set_xlabel("Number of concept groups intervened on", fontsize=12)
        ax.set_ylabel("Test accuracy (%)", fontsize=12)
        src_label = "predicted" if args.concept_source == "predicted" else "GT (oracle)"
        ax.set_title(f"TTI Curve — {src_label} concepts\n"
                     f"Linear vs ANFIS C→Y  ({args.trials} trials per step)",
                     fontsize=12)
        ax.legend(fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.set_xlim(0, len(groups))
        ax.set_ylim(bottom=0)
        ax.set_xticks(range(0, len(groups) + 1, 4))

        fig.tight_layout()
        plot_path = out_dir / "tti_curve.png"
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        print(f"Saved {plot_path}")
        plt.close(fig)

    except ImportError:
        print("matplotlib not found — skipping plot")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TTI curve: linear vs ANFIS C→Y on CUB")

    p.add_argument("--linear_ckpt",    default="",
                   help="Trained ConceptClassifier (linear) state_dict")
    p.add_argument("--anfis_ckpt",     default="",
                   help="Trained FirstOrderANFISClassifier state_dict")
    p.add_argument("--num_rules",      type=int, default=1,
                   help="ANFIS rules per class (must match checkpoint)")
    p.add_argument("--stage1_ckpt",    default="",
                   help="Trained ConceptPredictor state_dict "
                        "(required when --concept_source predicted)")
    p.add_argument("--concept_source", default="predicted",
                   choices=["predicted", "gt"],
                   help="predicted: use stage-1 output as baseline; "
                        "gt: start from ground-truth (oracle upper bound)")
    p.add_argument("--data_dir",       default="data/class_attr_data_10")
    p.add_argument("--image_root",     default="data/CUB_200_2011")
    p.add_argument("--groups_json",    default="data/concept_groups_28.json")
    p.add_argument("--out_dir",        default="outputs/tti")
    p.add_argument("--trials",         type=int, default=10,
                   help="Random orderings per intervention step")
    p.add_argument("--batch_size",     type=int, default=64)
    p.add_argument("--num_workers",    type=int, default=4)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
