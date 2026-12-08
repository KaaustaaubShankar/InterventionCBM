"""
plot_tti_combined.py — TTI plots with all 6 models on one axes.

Same directory layout as plot_tti.py:
    outputs/expN/tti/<policy>/<config>_seed<seed>/tti_results.json

Produces, per detected policy:
    <policy>/seed{N}_combined.png / .json   — per-seed, all 6 models on one plot
    <policy>/summary_combined.png / .json   — mean ± std across seeds

And, when more than one policy is present:
    policy_combined.png / .json             — seed-averaged means, one subplot per policy

JSON table format (per-seed):
    { "n_replace": [...], "models": { "<label>": [y0, y1, ...], ... } }

JSON table format (summary):
    { "n_replace": [...], "models": { "<label>": { "mean": [...], "std": [...],
                                                   "seeds": [[...], ...] } } }

Usage:
    python src/plot_tti_combined.py --tti_dir outputs/exp10/tti \
                                    --out_dir  outputs/exp10/plots \
                                    --policies abstain zero oracle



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
FLAT  = ""

KNOWN_POLICIES = ["abstain", "zero", "oracle"]

PAIRS = {
    "small": {
        "linear": "small_linear",
        "anfis":  "small_anfis_r1",
        "dcnfis": "small_dcnfis_r1",
    },
    "large": {
        "linear": "large_linear_h512",
        "anfis":  "large_anfis_r4",
        "dcnfis": "large_dcnfis_r4",
    },
}

LABEL = {
    "small": {"linear": "Linear (small)",       "anfis": "ANFIS k=1 (small)",  "dcnfis": "DCNFIS k=1 (small)"},
    "large": {"linear": "Linear h=512 (large)", "anfis": "ANFIS k=4 (large)",  "dcnfis": "DCNFIS k=4 (large)"},
}

COLOR    = {"linear": "#2166ac", "anfis": "#d6604d", "dcnfis": "#1b9e77"}
SIZE_LS  = {"small": "-", "large": "--"}

POLICY_COLOR = {"abstain": "#2166ac", "zero": "#d6604d", "oracle": "#4daf4a"}
POLICY_LABEL = {"abstain": "Abstain", "zero": "Zero", "oracle": "Oracle"}


# ──────────────────────────────────────────────────────────────────────────────
# Layout helpers
# ──────────────────────────────────────────────────────────────────────────────

def run_dir(tti_dir: Path, policy: str, run_name: str) -> Path:
    base = tti_dir if policy == FLAT else tti_dir / policy
    return base / run_name


def detect_policies(tti_dir: Path) -> list[str]:
    found = [p for p in KNOWN_POLICIES if (tti_dir / p).is_dir()]
    return found if found else [FLAT]


def policy_tag(policy: str) -> str:
    return "flat" if policy == FLAT else policy


def policy_suffix(policy: str) -> str:
    return "" if policy == FLAT else f" — {policy}"


# ──────────────────────────────────────────────────────────────────────────────
# I/O
# ──────────────────────────────────────────────────────────────────────────────

def load(tti_dir: Path, policy: str, run_name: str) -> dict | None:
    p = run_dir(tti_dir, policy, run_name) / "tti_results.json"
    if not p.exists():
        print(f"  [skip] {p} not found")
        return None
    with open(p) as f:
        return json.load(f)


def curve(data: dict) -> tuple[np.ndarray, np.ndarray]:
    return np.array(data["n_replace"]), np.array(data["avg_max_curve"])


def save_json(path: Path, obj: dict) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    print(f"Saved {path}")


# ──────────────────────────────────────────────────────────────────────────────
# Axes styling
# ──────────────────────────────────────────────────────────────────────────────

def style_ax(ax: plt.Axes, title: str) -> None:
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Groups intervened", fontsize=10)
    ax.set_ylabel("Top-1 accuracy (%)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_xlim(left=0)


# ──────────────────────────────────────────────────────────────────────────────
# Draw all 6 models onto a single axes  (also builds table dict)
# ──────────────────────────────────────────────────────────────────────────────

def draw_all_six(ax: plt.Axes, tti_dir: Path, policy: str, seed: int
                 ) -> tuple[bool, dict]:
    """
    Plot all 6 curves for one seed onto ax.
    Returns (any_data, table) where table is ready to serialise as JSON.
    """
    table: dict = {"n_replace": None, "models": {}}
    any_data = False

    for scale in ("small", "large"):
        for model_key, run_prefix in PAIRS[scale].items():
            data = load(tti_dir, policy, f"{run_prefix}_seed{seed}")
            if data is None:
                continue
            any_data = True
            x, y = curve(data)
            if table["n_replace"] is None:
                table["n_replace"] = x.tolist()
            label = LABEL[scale][model_key]
            table["models"][label] = y.tolist()
            ax.plot(x, y, label=label,
                    color=COLOR[model_key], linestyle=SIZE_LS[scale], linewidth=2)

    return any_data, table


def draw_all_six_summary(ax: plt.Axes, tti_dir: Path, policy: str
                         ) -> tuple[bool, dict]:
    """
    Mean ± std across seeds for all 6 models onto ax.
    Returns (any_data, table).
    """
    table: dict = {"n_replace": None, "models": {}}
    any_data = False

    for scale in ("small", "large"):
        for model_key, run_prefix in PAIRS[scale].items():
            all_curves: list[np.ndarray] = []
            x_ref: np.ndarray | None = None
            for seed in SEEDS:
                data = load(tti_dir, policy, f"{run_prefix}_seed{seed}")
                if data is None:
                    continue
                x, y = curve(data)
                all_curves.append(y)
                x_ref = x
            if not all_curves or x_ref is None:
                continue
            any_data = True
            ys   = np.stack(all_curves)
            mean = ys.mean(axis=0)
            std  = ys.std(axis=0)
            color = COLOR[model_key]
            ls    = SIZE_LS[scale]
            label = LABEL[scale][model_key]

            if table["n_replace"] is None:
                table["n_replace"] = x_ref.tolist()
            table["models"][label] = {
                "mean":  mean.tolist(),
                "std":   std.tolist(),
                "seeds": [y.tolist() for y in all_curves],
            }

            for y in all_curves:
                ax.plot(x_ref, y, color=color, linestyle=ls,
                        linewidth=0.8, alpha=0.3, label="_")
            ax.fill_between(x_ref, mean - std, mean + std, color=color, alpha=0.15)
            ax.plot(x_ref, mean, label=label,
                    color=color, linestyle=ls, linewidth=2.5)

    return any_data, table


# ──────────────────────────────────────────────────────────────────────────────
# Per-seed figures
# ──────────────────────────────────────────────────────────────────────────────

def plot_per_seed(tti_dir: Path, out_dir: Path, policy: str) -> None:
    for seed in SEEDS:
        fig, ax = plt.subplots(figsize=(8, 5))
        fig.suptitle(f"Test-Time Intervention — Seed {seed}{policy_suffix(policy)}",
                     fontsize=13)

        any_data, table = draw_all_six(ax, tti_dir, policy, seed)
        if not any_data:
            plt.close(fig)
            continue

        style_ax(ax, "All Models  (solid = small · dashed = large)")
        fig.tight_layout()

        stem = out_dir / f"seed{seed}_combined"
        fig.savefig(stem.with_suffix(".png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {stem.with_suffix('.png')}")

        save_json(stem.with_suffix(".json"), table)


# ──────────────────────────────────────────────────────────────────────────────
# Summary figure
# ──────────────────────────────────────────────────────────────────────────────

def plot_summary(tti_dir: Path, out_dir: Path, policy: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.suptitle(
        f"Test-Time Intervention — Seed-Averaged Summary{policy_suffix(policy)}",
        fontsize=13,
    )

    any_data, table = draw_all_six_summary(ax, tti_dir, policy)
    if not any_data:
        plt.close(fig)
        return

    style_ax(ax, "All Models  (solid = small · dashed = large)")
    fig.tight_layout()

    stem = out_dir / "summary_combined"
    fig.savefig(stem.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem.with_suffix('.png')}")

    save_json(stem.with_suffix(".json"), table)


# ──────────────────────────────────────────────────────────────────────────────
# Policy-comparison figure
# ──────────────────────────────────────────────────────────────────────────────

def _mean_curve(tti_dir: Path, policy: str, run_prefix: str):
    all_curves: list[np.ndarray] = []
    x_ref: np.ndarray | None = None
    for seed in SEEDS:
        data = load(tti_dir, policy, f"{run_prefix}_seed{seed}")
        if data is None:
            continue
        x, y = curve(data)
        all_curves.append(y)
        x_ref = x
    if not all_curves or x_ref is None:
        return None
    return x_ref, np.stack(all_curves).mean(axis=0)


def plot_policy_comparison(tti_dir: Path, out_dir: Path,
                           policies: list[str]) -> None:
    real = [p for p in policies if p != FLAT]
    if len(real) < 2:
        return

    n = len(real)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), sharey=True)
    if n == 1:
        axes = [axes]
    fig.suptitle(
        "Test-Time Intervention — Policy Comparison (seed mean)\n"
        "solid = small · dashed = large",
        fontsize=13,
    )

    # table: { policy: { n_replace, models: { label: [mean...] } } }
    table: dict = {}
    any_data = False

    for ax, policy in zip(axes, real):
        pol_label = POLICY_LABEL.get(policy, policy)
        table[policy] = {"n_replace": None, "models": {}}

        for scale in ("small", "large"):
            for model_key, run_prefix in PAIRS[scale].items():
                res = _mean_curve(tti_dir, policy, run_prefix)
                if res is None:
                    continue
                any_data = True
                x, mean = res
                label = LABEL[scale][model_key]
                if table[policy]["n_replace"] is None:
                    table[policy]["n_replace"] = x.tolist()
                table[policy]["models"][label] = mean.tolist()
                ax.plot(x, mean, label=label,
                        color=COLOR[model_key], linestyle=SIZE_LS[scale], linewidth=2)

        style_ax(ax, f"{pol_label}  (all models)")

    if not any_data:
        plt.close(fig)
        return

    fig.tight_layout()
    stem = out_dir / "policy_combined"
    fig.savefig(stem.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem.with_suffix('.png')}")

    save_json(stem.with_suffix(".json"), table)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(
        description="Plot TTI results with all 6 models on one axes"
    )
    p.add_argument("--tti_dir", default="outputs/exp10/tti")
    p.add_argument("--out_dir",  default="outputs/exp10/plots")
    p.add_argument("--policies", nargs="*", default=None)
    args = p.parse_args()

    tti_dir  = Path(args.tti_dir)
    out_root = Path(args.out_dir)

    policies = args.policies if args.policies else detect_policies(tti_dir)
    print(f"Policies: {[policy_tag(p) for p in policies]}")

    for policy in policies:
        out_dir = out_root if policy == FLAT else out_root / policy
        out_dir.mkdir(parents=True, exist_ok=True)
        plot_per_seed(tti_dir, out_dir, policy)
        plot_summary(tti_dir, out_dir, policy)

    out_root.mkdir(parents=True, exist_ok=True)
    plot_policy_comparison(tti_dir, out_root, policies)


if __name__ == "__main__":
    main()
