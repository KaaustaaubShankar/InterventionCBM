"""
eval_noise_robustness.py — Compare noise robustness of linear vs ANFIS C→Y classifiers.

Loads ground-truth test concepts from test.pkl and evaluates class accuracy under
two noise regimes across a sweep of noise levels:

  1. Gaussian noise  — add N(0, σ²) to each concept, then clamp to [0,1]
  2. Random flip     — independently flip each binary concept with probability p

Each noise level is repeated --trials times with different random seeds to get
a stable mean ± std.  Results saved as CSV and a matplotlib figure.

Usage:
    python src/eval_noise_robustness.py \\
        --linear_ckpt  outputs/independent/seed_1/stage2/best_model_1.pth \\
        --anfis_ckpt   outputs/independent/seed_1/stage2/best_model_1.pth \\
        --data_dir     data/class_attr_data_10 \\
        --out_dir      outputs/noise_robustness
"""
from __future__ import annotations

import argparse
import csv
import pickle
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import sys
sys.path.insert(0, str(Path(__file__).parent))

from model import ConceptClassifier, FirstOrderANFISClassifier
from data  import N_CLASSES, N_CONCEPTS


# ─────────────────────────────────────────────────────────────────────────────
# Data helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_gt_concepts(pkl_paths: list[Path]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (concepts [N,112] float32, labels [N] long) from pkl files."""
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


# ─────────────────────────────────────────────────────────────────────────────
# Noise functions
# ─────────────────────────────────────────────────────────────────────────────

def add_gaussian_noise(concepts: torch.Tensor, sigma: float) -> torch.Tensor:
    """Add N(0, sigma²) noise and clamp to [0, 1]."""
    return (concepts + torch.randn_like(concepts) * sigma).clamp(0.0, 1.0)


def add_flip_noise(concepts: torch.Tensor, flip_prob: float) -> torch.Tensor:
    """Flip each binary concept with probability flip_prob.
    GT concepts are {0,1}; we treat threshold 0.5 as the binary value."""
    binary = (concepts >= 0.5).float()
    mask   = (torch.rand_like(binary) < flip_prob)
    return torch.where(mask, 1.0 - binary, binary)


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(
    model: nn.Module,
    concepts: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    batch_size: int = 512,
) -> float:
    """Return top-1 class accuracy (%) on the given concept/label tensors."""
    model.eval()
    loader = DataLoader(TensorDataset(concepts, labels),
                        batch_size=batch_size, shuffle=False)
    correct = total = 0
    for c, y in loader:
        c, y = c.to(device), y.to(device)
        logits = model(c)
        correct += (logits.argmax(1) == y).sum().item()
        total   += y.size(0)
    return 100.0 * correct / total


def sweep_noise(
    model: nn.Module,
    concepts: torch.Tensor,
    labels: torch.Tensor,
    noise_levels: list[float],
    noise_fn,
    trials: int,
    device: torch.device,
) -> tuple[list[float], list[float]]:
    """Return (means, stds) of accuracy over noise_levels, averaged over trials."""
    means, stds = [], []
    for level in noise_levels:
        accs = []
        for t in range(trials):
            torch.manual_seed(t)
            noisy = noise_fn(concepts, level)
            accs.append(evaluate(model, noisy, labels, device))
        means.append(float(np.mean(accs)))
        stds.append(float(np.std(accs)))
    return means, stds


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
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(args: argparse.Namespace) -> None:
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load test concepts ────────────────────────────────────────────────────
    data_dir = Path(args.data_dir)
    print("Loading test concepts…")
    concepts, labels = load_gt_concepts([data_dir / "test.pkl"])
    print(f"  {concepts.shape[0]} test samples, {N_CONCEPTS} concepts, {N_CLASSES} classes")

    # ── Baseline accuracy (no noise) ─────────────────────────────────────────
    models: dict[str, nn.Module] = {}

    if args.linear_ckpt:
        print(f"Loading linear C→Y from {args.linear_ckpt}")
        models["Linear"] = load_linear(Path(args.linear_ckpt), device)
    if args.anfis_ckpt:
        print(f"Loading ANFIS C→Y from {args.anfis_ckpt}")
        models["ANFIS"] = load_anfis(Path(args.anfis_ckpt), args.num_rules, device)

    if not models:
        raise ValueError("Provide at least one of --linear_ckpt / --anfis_ckpt")

    for name, model in models.items():
        acc = evaluate(model, concepts, labels, device)
        print(f"  {name} baseline (no noise): {acc:.2f}%")

    # ── Noise sweeps ─────────────────────────────────────────────────────────
    gaussian_levels = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    flip_levels     = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]

    results: dict[str, dict] = {name: {} for name in models}

    for name, model in models.items():
        print(f"\n[{name}] Gaussian noise sweep…")
        gm, gs = sweep_noise(model, concepts, labels,
                             gaussian_levels, add_gaussian_noise,
                             args.trials, device)
        results[name]["gaussian_means"] = gm
        results[name]["gaussian_stds"]  = gs
        for lvl, m, s in zip(gaussian_levels, gm, gs):
            print(f"  σ={lvl:.2f}  acc={m:.2f}% ± {s:.2f}%")

        print(f"\n[{name}] Flip noise sweep…")
        fm, fs = sweep_noise(model, concepts, labels,
                             flip_levels, add_flip_noise,
                             args.trials, device)
        results[name]["flip_means"] = fm
        results[name]["flip_stds"]  = fs
        for lvl, m, s in zip(flip_levels, fm, fs):
            print(f"  p={lvl:.2f}  acc={m:.2f}% ± {s:.2f}%")

    # ── Save CSV ──────────────────────────────────────────────────────────────
    for noise_type, levels, key_m, key_s in [
        ("gaussian", gaussian_levels, "gaussian_means", "gaussian_stds"),
        ("flip",     flip_levels,     "flip_means",     "flip_stds"),
    ]:
        csv_path = out_dir / f"noise_{noise_type}.csv"
        fieldnames = ["noise_level"] + [f"{n}_mean" for n in models] + [f"{n}_std" for n in models]
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames)
            w.writeheader()
            for i, lvl in enumerate(levels):
                row = {"noise_level": lvl}
                for name in models:
                    row[f"{name}_mean"] = results[name][key_m][i]
                    row[f"{name}_std"]  = results[name][key_s][i]
                w.writerow(row)
        print(f"\nSaved {csv_path}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    try:
        import matplotlib.pyplot as plt

        colors = {"Linear": "#e07b39", "ANFIS": "#3a7ebf"}
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=False)

        for ax, (noise_type, levels, key_m, key_s, xlabel) in zip(axes, [
            ("Gaussian noise", gaussian_levels, "gaussian_means", "gaussian_stds", "σ (std dev)"),
            ("Flip noise",     flip_levels,     "flip_means",     "flip_stds",     "Flip probability p"),
        ]):
            for name, model in models.items():
                m = np.array(results[name][key_m])
                s = np.array(results[name][key_s])
                c = colors.get(name, "gray")
                ax.plot(levels, m, marker="o", label=name, color=c, linewidth=2)
                ax.fill_between(levels, m - s, m + s, alpha=0.15, color=c)

            ax.set_title(noise_type, fontsize=13)
            ax.set_xlabel(xlabel, fontsize=11)
            ax.set_ylabel("Test accuracy (%)", fontsize=11)
            ax.legend(fontsize=10)
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.set_xlim(levels[0], levels[-1])
            ax.set_ylim(bottom=0)

        fig.suptitle("C→Y Noise Robustness: Linear vs ANFIS", fontsize=14, fontweight="bold")
        fig.tight_layout()

        plot_path = out_dir / "noise_robustness.png"
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        print(f"Saved {plot_path}")
        plt.close(fig)

    except ImportError:
        print("matplotlib not found — skipping plot (CSV results still saved)")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Noise robustness evaluation for C→Y classifiers")
    p.add_argument("--linear_ckpt", default="",
                   help="Path to trained ConceptClassifier (linear) state_dict")
    p.add_argument("--anfis_ckpt",  default="",
                   help="Path to trained FirstOrderANFISClassifier state_dict")
    p.add_argument("--num_rules",   type=int, default=1,
                   help="ANFIS rules per class (must match checkpoint)")
    p.add_argument("--data_dir",    default="data/class_attr_data_10")
    p.add_argument("--out_dir",     default="outputs/noise_robustness")
    p.add_argument("--trials",      type=int, default=10,
                   help="Random trials per noise level (for mean/std)")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())


python src/eval_sequential.py \
    --stage1_ckpt outputs/independent/seed_1/stage1/best_model_1.pth \
    --linear_ckpt outputs/independent/seed_1/stage2_linear/best_model_1.pth \
    --anfis_ckpt  outputs/independent/seed_1/stage2_anfis/best_model_1.pth