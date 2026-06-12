"""
plot_tti.py — TTI comparison plots for Experiment 4.

Reads outputs/exp4/tti/ and produces:
  seed{N}_comparison.png  — per-seed side-by-side (small and large pairs)
  summary_comparison.png  — mean ± std across seeds for each scale/model pair

Usage:
    python src/plot_tti.py [--tti_dir outputs/exp4/tti] [--out_dir outputs/exp4/plots]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

SEEDS = [1, 2, 3]

PAIRS = {
    "small": {
        "linear": "small_linear",
        "anfis":  "small_anfis_r1",
    },
    "large": {
        "linear": "large_linear_h512",
        "anfis":  "large_anfis_r4",
    },
}

LABEL = {
    "small": {"linear": "Linear",       "anfis": "ANFIS (k=1)"},
    "large": {"linear": "Linear (h=512)", "anfis": "ANFIS (k=4)"},
}

COLOR = {"linear": "#2166ac", "anfis": "#d6604d"}  # blue / red-orange


# ──────────────────────────────────────────────────────────────────────────────
# I/O helpers
# ──────────────────────────────────────────────────────────────────────────────

def load(tti_dir: Path, run_name: str) -> dict | None:
    p = tti_dir / run_name / "tti_results.json"
    if not p.exists():
        print(f"  [skip] {p} not found")
        return None
    with open(p) as f:
        return json.load(f)


def curve(data: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (x, y) arrays from avg_max_curve."""
    return np.array(data["n_replace"]), np.array(data["avg_max_curve"])


# ──────────────────────────────────────────────────────────────────────────────
# Plot helpers
# ──────────────────────────────────────────────────────────────────────────────

def style_ax(ax: plt.Axes, title: str) -> None:
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Groups intervened", fontsize=10)
    ax.set_ylabel("Top-1 accuracy (%)", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_xlim(left=0)


# ──────────────────────────────────────────────────────────────────────────────
# Per-seed figures
# ──────────────────────────────────────────────────────────────────────────────

def plot_per_seed(tti_dir: Path, out_dir: Path) -> None:
    for seed in SEEDS:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
        fig.suptitle(f"Test-Time Intervention — Seed {seed}", fontsize=13)

        for ax, (scale, models) in zip(axes, PAIRS.items()):
            for model_key, run_prefix in models.items():
                run_name = f"{run_prefix}_seed{seed}"
                data = load(tti_dir, run_name)
                if data is None:
                    continue
                x, y = curve(data)
                ax.plot(x, y,
                        label=LABEL[scale][model_key],
                        color=COLOR[model_key],
                        linewidth=2,
                        marker="o", markersize=3)

            scale_title = "Small" if scale == "small" else "Large"
            style_ax(ax, f"{scale_title} Models — Seed {seed}")

        fig.tight_layout()
        out_path = out_dir / f"seed{seed}_comparison.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Summary figure (mean ± std across seeds)
# ──────────────────────────────────────────────────────────────────────────────

def plot_summary(tti_dir: Path, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
    fig.suptitle("Test-Time Intervention — Seed-Averaged Summary", fontsize=13)

    for ax, (scale, models) in zip(axes, PAIRS.items()):
        for model_key, run_prefix in models.items():
            all_curves: list[np.ndarray] = []
            x_ref: np.ndarray | None = None

            for seed in SEEDS:
                run_name = f"{run_prefix}_seed{seed}"
                data = load(tti_dir, run_name)
                if data is None:
                    continue
                x, y = curve(data)
                all_curves.append(y)
                x_ref = x

            if not all_curves or x_ref is None:
                continue

            ys = np.stack(all_curves)        # [n_seeds, n_steps]
            mean = ys.mean(axis=0)
            std  = ys.std(axis=0)

            label = LABEL[scale][model_key]
            color = COLOR[model_key]

            # Individual seed traces (thin, semi-transparent)
            for i, y in enumerate(all_curves):
                ax.plot(x_ref, y,
                        color=color, linewidth=0.8, alpha=0.3,
                        label=f"_seed{i+1}")

            # Mean ± std band
            ax.fill_between(x_ref, mean - std, mean + std,
                            color=color, alpha=0.15)
            ax.plot(x_ref, mean,
                    label=label,
                    color=color, linewidth=2.5, marker="o", markersize=3)

        scale_title = "Small" if scale == "small" else "Large"
        style_ax(ax, f"{scale_title} Models — All Seeds")

    fig.tight_layout()
    out_path = out_dir / "summary_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="Plot Experiment 4 TTI results")
    p.add_argument("--tti_dir", default="outputs/exp4/tti",
                   help="Directory containing per-run TTI result folders")
    p.add_argument("--out_dir", default="outputs/exp4/plots",
                   help="Directory to write PNG files")
    args = p.parse_args()

    tti_dir = Path(args.tti_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_per_seed(tti_dir, out_dir)
    plot_summary(tti_dir, out_dir)


if __name__ == "__main__":
    main()
