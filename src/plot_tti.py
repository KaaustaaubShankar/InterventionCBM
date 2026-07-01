"""
plot_tti.py — TTI comparison plots for Experiment 4.

Handles the policy-namespaced layout written by tti.sh:

    outputs/exp4/tti/<policy>/<config>_seed<seed>/tti_results.json

where <policy> is one of {abstain, zero, oracle}. The legacy flat layout
(outputs/exp4/tti/<config>_seed<seed>/) is still supported and treated as a
single unnamed policy.

Produces, per detected policy:
    <policy>/seed{N}_comparison.png  — per-seed side-by-side (small / large pairs)
    <policy>/summary_comparison.png  — mean ± std across seeds

And, when more than one policy is present:
    policy_comparison.png            — seed-averaged means, one line per policy
                                       (color = policy, marker/linestyle = model)

Usage:
    python src/plot_tti.py [--tti_dir outputs/exp4/tti] [--out_dir outputs/exp4/plots]
                           [--policies abstain zero oracle]

DCNFIS weighted-average variant:
    The "dcnfis_wavg" model (DCNFISClassifier with --dcnfis_aggregation
    weighted_avg) is retrained into its own experiment directory rather than
    alongside the original logsumexp DCNFIS runs (e.g. exp10_dcnfis_wavg.sh
    writes to outputs/exp12/tti while the linear/ANFIS/DCNFIS baselines stay
    under outputs/exp10/tti). Pass --wavg_tti_dir to point at that second
    directory; it defaults to --tti_dir if omitted (i.e. all four models read
    from the same place). Policy subfolders are still auto-detected from the
    primary --tti_dir only.

    python src/plot_tti.py --tti_dir outputs/exp10/tti \\
                           --wavg_tti_dir outputs/exp12/tti \\
                           --out_dir outputs/exp10/plots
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

# Sentinel policy name for the legacy flat layout (no policy subfolder).
FLAT = ""

# Policies we know how to render, in canonical order. Auto-detection is
# restricted to these (plus FLAT) but order/labels live here.
KNOWN_POLICIES = ["abstain", "zero", "oracle"]

PAIRS = {
    "small": {
        "linear": "small_linear",
        "anfis":  "small_anfis_r1",
        "dcnfis": "small_dcnfis_r1",
        "dcnfis_wavg": "small_dcnfis_r1_wavg",
    },
    "large": {
        "linear": "large_linear_h512",
        "anfis":  "large_anfis_r4",
        "dcnfis": "large_dcnfis_r4",
        "dcnfis_wavg": "large_dcnfis_r4_wavg",
    },
}

LABEL = {
    "small": {"linear": "Linear",        "anfis": "ANFIS (k=1)", "dcnfis": "DCNFIS (k=1)",
              "dcnfis_wavg": "DCNFIS-WAvg (k=1)"},
    "large": {"linear": "Linear (h=512)", "anfis": "ANFIS (k=4)", "dcnfis": "DCNFIS (k=4)",
              "dcnfis_wavg": "DCNFIS-WAvg (k=4)"},
}

# blue / red-orange / green / purple
COLOR = {"linear": "#2166ac", "anfis": "#d6604d", "dcnfis": "#1b9e77", "dcnfis_wavg": "#7570b3"}

# Models that live in a separate experiment directory from the rest (see
# --wavg_tti_dir in main()); everything else reads from the primary --tti_dir.
SEPARATE_DIR_MODELS = {"dcnfis_wavg"}

# Policy styling for the overlay plot.
POLICY_COLOR = {"abstain": "#2166ac", "zero": "#d6604d", "oracle": "#4daf4a"}
POLICY_LABEL = {"abstain": "abstain", "zero": "zero", "oracle": "oracle"}
MODEL_STYLE = {"linear": "-", "anfis": "--", "dcnfis": ":", "dcnfis_wavg": "-."}  # solid/dashed/dotted/dash-dot


# ──────────────────────────────────────────────────────────────────────────────
# Layout discovery
# ──────────────────────────────────────────────────────────────────────────────

def run_dir(tti_dir: Path, policy: str, run_name: str) -> Path:
    """Resolve the result folder for a (policy, run) under either layout."""
    base = tti_dir if policy == FLAT else tti_dir / policy
    return base / run_name


def detect_policies(tti_dir: Path) -> list[str]:
    """Return the policy subfolders present, or [FLAT] for the legacy layout."""
    found = [p for p in KNOWN_POLICIES if (tti_dir / p).is_dir()]
    if found:
        return found
    # No policy subdirs — assume flat layout if any run folder exists directly.
    return [FLAT]


# ──────────────────────────────────────────────────────────────────────────────
# I/O helpers
# ──────────────────────────────────────────────────────────────────────────────

def load(tti_dir: Path, policy: str, run_name: str) -> dict | None:
    p = run_dir(tti_dir, policy, run_name) / "tti_results.json"
    if not p.exists():
        print(f"  [skip] {p} not found")
        return None
    with open(p) as f:
        return json.load(f)


def curve(data: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (x, y) arrays from avg_max_curve."""
    return np.array(data["n_replace"]), np.array(data["avg_max_curve"])


def policy_tag(policy: str) -> str:
    return "flat" if policy == FLAT else policy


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


def policy_suffix(policy: str) -> str:
    return "" if policy == FLAT else f" — {policy}"


# ──────────────────────────────────────────────────────────────────────────────
# Per-seed figures
# ──────────────────────────────────────────────────────────────────────────────

def plot_per_seed(tti_dirs: dict[str, Path], out_dir: Path, policy: str) -> None:
    for seed in SEEDS:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
        fig.suptitle(
            f"Test-Time Intervention — Seed {seed}{policy_suffix(policy)}",
            fontsize=13,
        )

        any_data = False
        for ax, (scale, models) in zip(axes, PAIRS.items()):
            for model_key, run_prefix in models.items():
                run_name = f"{run_prefix}_seed{seed}"
                data = load(tti_dirs[model_key], policy, run_name)
                if data is None:
                    continue
                any_data = True
                x, y = curve(data)
                ax.plot(x, y,
                        label=LABEL[scale][model_key],
                        color=COLOR[model_key],
                        linestyle=MODEL_STYLE[model_key],
                        linewidth=2)

            scale_title = "Small" if scale == "small" else "Large"
            style_ax(ax, f"{scale_title} Models — Seed {seed}")

        if not any_data:
            plt.close(fig)
            continue

        fig.tight_layout()
        out_path = out_dir / f"seed{seed}_comparison.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Summary figure (mean ± std across seeds)
# ──────────────────────────────────────────────────────────────────────────────

def plot_summary(tti_dirs: dict[str, Path], out_dir: Path, policy: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
    fig.suptitle(
        f"Test-Time Intervention — Seed-Averaged Summary{policy_suffix(policy)}",
        fontsize=13,
    )

    any_data = False
    for ax, (scale, models) in zip(axes, PAIRS.items()):
        for model_key, run_prefix in models.items():
            all_curves: list[np.ndarray] = []
            x_ref: np.ndarray | None = None

            for seed in SEEDS:
                run_name = f"{run_prefix}_seed{seed}"
                data = load(tti_dirs[model_key], policy, run_name)
                if data is None:
                    continue
                x, y = curve(data)
                all_curves.append(y)
                x_ref = x

            if not all_curves or x_ref is None:
                continue
            any_data = True

            ys = np.stack(all_curves)        # [n_seeds, n_steps]
            mean = ys.mean(axis=0)
            std  = ys.std(axis=0)

            label = LABEL[scale][model_key]
            color = COLOR[model_key]

            ls = MODEL_STYLE[model_key]

            # Individual seed traces (thin, semi-transparent)
            for i, y in enumerate(all_curves):
                ax.plot(x_ref, y,
                        color=color, linestyle=ls, linewidth=0.8, alpha=0.3,
                        label=f"_seed{i+1}")

            # Mean ± std band
            ax.fill_between(x_ref, mean - std, mean + std,
                            color=color, alpha=0.15)
            ax.plot(x_ref, mean,
                    label=label,
                    color=color, linestyle=ls, linewidth=2.5)

        scale_title = "Small" if scale == "small" else "Large"
        style_ax(ax, f"{scale_title} Models — All Seeds")

    if not any_data:
        plt.close(fig)
        return

    fig.tight_layout()
    out_path = out_dir / "summary_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Policy-comparison figure (seed-averaged means, one line per policy)
# ──────────────────────────────────────────────────────────────────────────────

def _mean_curve(tti_dir: Path, policy: str, run_prefix: str):
    """Seed-averaged (x, mean) for one run, or None."""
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


def plot_policy_comparison(tti_dirs: dict[str, Path], out_dir: Path,
                           policies: list[str]) -> None:
    real = [p for p in policies if p != FLAT]
    if len(real) < 2:
        return  # nothing to compare

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
    fig.suptitle("Test-Time Intervention — Policy Comparison (seed mean)",
                 fontsize=13)

    any_data = False
    for ax, (scale, models) in zip(axes, PAIRS.items()):
        for model_key, run_prefix in models.items():
            for policy in real:
                res = _mean_curve(tti_dirs[model_key], policy, run_prefix)
                if res is None:
                    continue
                any_data = True
                x, mean = res
                ax.plot(x, mean,
                        label=f"{LABEL[scale][model_key]} — {POLICY_LABEL[policy]}",
                        color=POLICY_COLOR.get(policy, "#777777"),
                        linestyle=MODEL_STYLE[model_key],
                        linewidth=2)

        scale_title = "Small" if scale == "small" else "Large"
        style_ax(ax, f"{scale_title} Models — Policies")

    if not any_data:
        plt.close(fig)
        return

    fig.tight_layout()
    out_path = out_dir / "policy_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="Plot Experiment 4 TTI results")
    p.add_argument("--tti_dir", default="outputs/exp4/tti",
                   help="Directory containing policy subfolders (or flat runs)")
    p.add_argument("--wavg_tti_dir", default=None,
                   help="Directory for the dcnfis_wavg runs, if trained into a "
                        "separate experiment dir (e.g. outputs/exp12/tti while "
                        "--tti_dir stays outputs/exp10/tti). Defaults to --tti_dir.")
    p.add_argument("--out_dir", default="outputs/exp4/plots",
                   help="Directory to write PNG files")
    p.add_argument("--policies", nargs="*", default=None,
                   help="Policies to plot (default: auto-detect from tti_dir)")
    args = p.parse_args()

    tti_dir = Path(args.tti_dir)
    wavg_dir = Path(args.wavg_tti_dir) if args.wavg_tti_dir else tti_dir
    tti_dirs = {model_key: (wavg_dir if model_key in SEPARATE_DIR_MODELS else tti_dir)
                for scale_models in PAIRS.values() for model_key in scale_models}
    out_root = Path(args.out_dir)

    policies = args.policies if args.policies else detect_policies(tti_dir)
    print(f"Policies: {[policy_tag(p) for p in policies]}")
    if wavg_dir != tti_dir:
        print(f"dcnfis_wavg runs read from: {wavg_dir}")

    for policy in policies:
        # Flat layout writes straight into out_root; policies get a subfolder.
        out_dir = out_root if policy == FLAT else out_root / policy
        out_dir.mkdir(parents=True, exist_ok=True)
        plot_per_seed(tti_dirs, out_dir, policy)
        plot_summary(tti_dirs, out_dir, policy)

    out_root.mkdir(parents=True, exist_ok=True)
    plot_policy_comparison(tti_dirs, out_root, policies)


if __name__ == "__main__":
    main()
