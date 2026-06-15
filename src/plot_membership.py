"""
plot_membership.py — Visualize the Gaussian membership functions of a trained
FirstOrderANFISClassifier (Stage 2, classifier_kind="anfis").

The ANFIS antecedents are Gaussians over each concept input x in [0, 1]:

    membership(x) = exp(-0.5 * ((x - center) / sigma)^2)

with learnable parameters of shape (num_classes, num_rules, num_concepts):
    rule_centers     -> center
    rule_log_sigmas  -> sigma = softplus(rule_log_sigmas) + 1e-6

There are num_classes(200) x num_rules x num_concepts(112) membership functions,
far too many to draw individually, so this script produces aggregate views:

  1. average_membership.png   — the mean membership curve over x in [0, 1],
                                averaged across every (class, rule, concept),
                                with a +/- 1 std band. The "typical" shape.
  2. per_concept_heatmap.png  — mean membership over x for each concept
                                (112 rows x x-grid), revealing which concepts
                                the rules are tuned to fire ON (high x) vs OFF.
  3. param_distributions.png  — histograms of learned centers and sigmas.
  4. example_functions.png    — a small grid of individual membership curves
                                for a few sampled (class, rule, concept) triples.

The shapes (classes, rules, concepts) are read directly from the checkpoint,
so no --num_rules flag is needed.

Usage:
    python src/plot_membership.py CKPT [--out_dir DIR] [--grid N] [--examples N]

Example:
    python src/plot_membership.py \
        outputs/exp2/seed_1_anfis_r4/stage2_anfis_r4/best_model_1.pth \
        --out_dir outputs/exp2/membership_anfis_r4_seed1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F


def load_params(ckpt: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (centers, sigmas) tensors of shape (C, R, M) from a checkpoint.

    Accepts either a raw state_dict or a dict with a nested state_dict.
    """
    state = torch.load(ckpt, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    try:
        centers = state["rule_centers"]
        log_sigmas = state["rule_log_sigmas"]
    except KeyError as e:
        keys = ", ".join(list(state.keys())[:8])
        raise KeyError(
            f"Checkpoint {ckpt} has no ANFIS params (looked for 'rule_centers'). "
            f"Is this an ANFIS Stage-2 model? First keys: {keys}"
        ) from e

    sigmas = F.softplus(log_sigmas) + 1e-6
    return centers, sigmas


def gaussian(x: np.ndarray, center: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Membership over x. Broadcasts: x is (G,), center/sigma are (...,)."""
    z = (x[:, None] - center[None, :]) / sigma[None, :]  # (G, K)
    return np.exp(-0.5 * z**2)


def plot_average(centers, sigmas, x, out_dir):
    """Mean membership curve over all (class, rule, concept), with std band."""
    c = centers.reshape(-1).numpy()
    s = sigmas.reshape(-1).numpy()
    curves = gaussian(x, c, s)  # (G, K)
    mean = curves.mean(axis=1)
    std = curves.std(axis=1)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(x, mean, color="C0", lw=2, label="mean membership")
    ax.fill_between(x, mean - std, mean + std, color="C0", alpha=0.2,
                    label="±1 std")
    ax.set_xlabel("concept activation  x  (sigmoid output, 0–1)")
    ax.set_ylabel("membership μ(x)")
    ax.set_title(f"Average membership function\n(over {c.size:,} class×rule×concept Gaussians)")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0, 1)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = out_dir / "average_membership.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_per_concept_heatmap(centers, sigmas, x, out_dir):
    """Mean membership over x for each concept (averaged across class & rule)."""
    M = centers.shape[-1]
    c = centers.permute(2, 0, 1).reshape(M, -1).numpy()  # (M, C*R)
    s = sigmas.permute(2, 0, 1).reshape(M, -1).numpy()    # (M, C*R)

    # For each concept, average the membership curve across its C*R Gaussians.
    heat = np.empty((M, x.size))
    for j in range(M):
        heat[j] = gaussian(x, c[j], s[j]).mean(axis=1)

    fig, ax = plt.subplots(figsize=(8, 9))
    im = ax.imshow(heat, aspect="auto", origin="lower", cmap="viridis",
                   extent=[0, 1, 0, M], vmin=0, vmax=1)
    ax.set_xlabel("concept activation  x")
    ax.set_ylabel("concept index")
    ax.set_title("Per-concept mean membership μ(x)\n(averaged across classes & rules)")
    fig.colorbar(im, ax=ax, label="membership μ(x)")
    fig.tight_layout()
    path = out_dir / "per_concept_heatmap.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_param_distributions(centers, sigmas, out_dir):
    """Histograms of learned centers and sigmas."""
    c = centers.reshape(-1).numpy()
    s = sigmas.reshape(-1).numpy()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(c, bins=60, color="C0", alpha=0.8)
    axes[0].set_title("Gaussian centers")
    axes[0].set_xlabel("center")
    axes[0].set_ylabel("count")
    axes[0].grid(alpha=0.3)

    axes[1].hist(s, bins=60, color="C1", alpha=0.8)
    axes[1].set_title("Gaussian widths (σ)")
    axes[1].set_xlabel("σ")
    axes[1].set_ylabel("count")
    axes[1].grid(alpha=0.3)

    fig.suptitle("Learned membership-function parameter distributions")
    fig.tight_layout()
    path = out_dir / "param_distributions.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_examples(centers, sigmas, x, out_dir, n=12, seed=0):
    """A grid of individual membership curves for sampled (class, rule, concept)."""
    C, R, M = centers.shape
    rng = np.random.default_rng(seed)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 2.3 * rows),
                             squeeze=False)
    for i in range(rows * cols):
        ax = axes[i // cols][i % cols]
        if i >= n:
            ax.axis("off")
            continue
        ci = rng.integers(C)
        ri = rng.integers(R)
        mi = rng.integers(M)
        center = centers[ci, ri, mi].item()
        sigma = sigmas[ci, ri, mi].item()
        mu = np.exp(-0.5 * ((x - center) / sigma) ** 2)
        ax.plot(x, mu, color="C2", lw=1.8)
        ax.axvline(center, color="gray", ls="--", lw=0.8)
        ax.set_title(f"cls {ci} · rule {ri} · concept {mi}\n"
                     f"c={center:.2f} σ={sigma:.2f}", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_xlim(0, 1)
        ax.tick_params(labelsize=7)
    fig.suptitle("Example individual membership functions")
    fig.tight_layout()
    path = out_dir / "example_functions.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ckpt", type=Path,
                   help="Path to a trained FirstOrderANFISClassifier state_dict")
    p.add_argument("--out_dir", type=Path, default=None,
                   help="Output dir for PNGs (default: <ckpt parent>/membership)")
    p.add_argument("--grid", type=int, default=200,
                   help="Number of x sample points in [0, 1] (default 200)")
    p.add_argument("--examples", type=int, default=12,
                   help="Number of example individual curves (default 12)")
    args = p.parse_args()

    centers, sigmas = load_params(args.ckpt)
    C, R, M = centers.shape

    out_dir = args.out_dir or (args.ckpt.parent / "membership")
    out_dir.mkdir(parents=True, exist_ok=True)

    x = np.linspace(0.0, 1.0, args.grid)

    print(f"Loaded ANFIS params: classes={C}  rules={R}  concepts={M}")
    print(f"  centers: min={centers.min():.3f} max={centers.max():.3f} "
          f"mean={centers.mean():.3f}")
    print(f"  sigmas : min={sigmas.min():.3f} max={sigmas.max():.3f} "
          f"mean={sigmas.mean():.3f}")
    print(f"Writing plots to {out_dir}/")

    for fn, args_ in [
        (plot_average, (centers, sigmas, x, out_dir)),
        (plot_per_concept_heatmap, (centers, sigmas, x, out_dir)),
        (plot_param_distributions, (centers, sigmas, out_dir)),
        (plot_examples, (centers, sigmas, x, out_dir, args.examples)),
    ]:
        path = fn(*args_)
        print(f"  wrote {path}")


if __name__ == "__main__":
    main()
