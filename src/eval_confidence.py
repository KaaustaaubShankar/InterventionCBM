"""
eval_confidence.py — Gate strength (ANFIS) vs softmax confidence (Linear).

Tests whether ANFIS gate strength is a better-calibrated uncertainty signal
than linear softmax confidence. Uses predicted concepts from Stage-1 (the
realistic setting — GT concepts would be trivially well-calibrated for both).

Three metrics:

  1. AUROC         — does confidence discriminate correct vs incorrect predictions?
  2. Selective prediction curve — accuracy vs coverage when abstaining on the
                    lowest-confidence examples (better signal → steeper curve)
  3. Reliability diagram — does the stated confidence match actual accuracy?

ANFIS confidence: gate strength of the predicted class — mean Gaussian membership
across all 112 concepts for the winning class prototype. Grounded interpretation:
"how similar is this concept vector to what I expect for this class?"

Linear confidence: max softmax probability — standard but tends to be overconfident.

Usage:
    python src/eval_confidence.py \\
        --stage1_ckpt  outputs/independent/seed_1/stage1/best_model_1.pth \\
        --linear_ckpt  outputs/independent/seed_1/stage2_linear/best_model_1.pth \\
        --anfis_ckpt   outputs/independent/seed_1/stage2_anfis/best_model_1.pth \\
        --data_dir     data/class_attr_data_10 \\
        --image_root   data/CUB_200_2011 \\
        --out_dir      outputs/eval/confidence
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import sys
sys.path.insert(0, str(Path(__file__).parent))

from model import ConceptClassifier, FirstOrderANFISClassifier, ConceptPredictor
from data  import N_CLASSES, N_CONCEPTS, load_data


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
# Confidence extraction
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def anfis_confidence(
    model: FirstOrderANFISClassifier,
    concepts: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    batch_size: int = 512,
) -> dict[str, np.ndarray]:
    """
    Returns per-sample: predicted class, correctness flag, and two confidence
    scores — gate of the predicted class, and max gate across all classes.

    The gate is recomputed explicitly so we can inspect it without changing
    model.py.  Computation matches FirstOrderANFISClassifier.forward() exactly.
    """
    model.eval()
    preds, correct_flags, gate_pred_vals, gate_max_vals = [], [], [], []

    for i in range(0, len(concepts), batch_size):
        c = concepts[i:i + batch_size].to(device)
        y = labels[i:i + batch_size].to(device)
        B = c.shape[0]

        # ── replicate ANFIS forward to capture gate ────────────────────────
        centers = model.rule_centers.unsqueeze(0)                   # (1, C, R, M)
        sigmas  = F.softplus(model.rule_log_sigmas).unsqueeze(0) + 1e-6
        x       = c.unsqueeze(1).unsqueeze(2)                       # (B, 1, 1, M)

        membership   = torch.exp(-0.5 * ((x - centers) / sigmas).pow(2))  # (B, C, R, M)
        rule_weights = membership.mean(dim=-1)                             # (B, C, R)

        w           = model.rule_consequent_w.unsqueeze(0)          # (1, C, R, M)
        b           = model.rule_consequent_b.unsqueeze(0)          # (1, C, R)
        rule_out    = (w * x).sum(dim=-1) + b                       # (B, C, R)
        logits      = (rule_weights * rule_out).sum(dim=-1)         # (B, C)

        pred = logits.argmax(dim=-1)                                 # (B,)
        # R=1 → squeeze last dim; gate in (0, 1]
        gate_all  = rule_weights[:, :, 0]                            # (B, C)
        gate_pred = gate_all[torch.arange(B, device=device), pred]  # (B,)
        gate_max  = gate_all.max(dim=-1).values                     # (B,)

        preds.append(pred.cpu())
        correct_flags.append((pred == y).cpu())
        gate_pred_vals.append(gate_pred.cpu())
        gate_max_vals.append(gate_max.cpu())

    return {
        "preds":      torch.cat(preds).numpy(),
        "correct":    torch.cat(correct_flags).numpy().astype(int),
        "gate_pred":  torch.cat(gate_pred_vals).numpy(),   # primary signal
        "gate_max":   torch.cat(gate_max_vals).numpy(),
    }


@torch.no_grad()
def linear_confidence(
    model: ConceptClassifier,
    concepts: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    batch_size: int = 512,
) -> dict[str, np.ndarray]:
    """
    Returns per-sample: predicted class, correctness flag, softmax max, and
    logit gap (top-1 minus top-2 logit — an alternative confidence measure).
    """
    model.eval()
    preds, correct_flags, softmax_vals, gap_vals = [], [], [], []

    for i in range(0, len(concepts), batch_size):
        c = concepts[i:i + batch_size].to(device)
        y = labels[i:i + batch_size].to(device)

        logits = model(c)
        probs  = F.softmax(logits, dim=-1)
        top2   = logits.topk(2, dim=-1).values

        pred = logits.argmax(dim=-1)
        preds.append(pred.cpu())
        correct_flags.append((pred == y).cpu())
        softmax_vals.append(probs.max(dim=-1).values.cpu())
        gap_vals.append((top2[:, 0] - top2[:, 1]).cpu())

    return {
        "preds":        torch.cat(preds).numpy(),
        "correct":      torch.cat(correct_flags).numpy().astype(int),
        "softmax_max":  torch.cat(softmax_vals).numpy(),   # primary signal
        "logit_gap":    torch.cat(gap_vals).numpy(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def auroc(correct: np.ndarray, confidence: np.ndarray) -> float:
    """AUROC of confidence as a binary predictor of correctness."""
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(correct, confidence))


def selective_prediction_curve(
    correct: np.ndarray,
    confidence: np.ndarray,
    n_points: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sweep a confidence threshold from high to low.
    At each threshold, compute accuracy on the retained (high-confidence) subset.

    Returns (coverage, accuracy) arrays — coverage is fraction of dataset retained.
    A better confidence signal produces higher accuracy at every coverage level.
    """
    order = np.argsort(confidence)[::-1]   # highest confidence first
    N = len(correct)
    steps = np.linspace(1, N, n_points, dtype=int)

    coverages, accs = [], []
    for k in steps:
        retained = order[:k]
        coverages.append(k / N)
        accs.append(correct[retained].mean() * 100.0)

    return np.array(coverages), np.array(accs)


def calibration_curve(
    correct: np.ndarray,
    confidence: np.ndarray,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Reliability diagram data: bin by confidence, report mean confidence and
    mean accuracy per bin.

    Returns (bin_centres, mean_confidence, mean_accuracy).
    ECE (Expected Calibration Error) is also returned separately.
    """
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centres, mean_conf, mean_acc, counts = [], [], [], []

    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (confidence >= lo) & (confidence < hi)
        if mask.sum() == 0:
            continue
        bin_centres.append((lo + hi) / 2)
        mean_conf.append(confidence[mask].mean())
        mean_acc.append(correct[mask].mean() * 100.0)
        counts.append(mask.sum())

    return (
        np.array(bin_centres),
        np.array(mean_conf),
        np.array(mean_acc),
        np.array(counts),
    )


def ece(correct: np.ndarray, confidence: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (lower is better)."""
    N = len(correct)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece_val = 0.0
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (confidence >= lo) & (confidence < hi)
        if mask.sum() == 0:
            continue
        acc  = correct[mask].mean()
        conf = confidence[mask].mean()
        ece_val += (mask.sum() / N) * abs(acc - conf)
    return float(ece_val)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(args: argparse.Namespace) -> None:
    torch.manual_seed(0); np.random.seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path(args.data_dir)

    # ── Load GT labels (always needed for correctness flags) ─────────────────
    print("Loading GT test concepts and labels…")
    gt_concepts, labels = load_gt([data_dir / "test.pkl"])
    N = len(labels)
    print(f"  {N} test samples")

    # ── Load concept source ───────────────────────────────────────────────────
    if args.stage1_ckpt:
        print("Running Stage-1 inference on test set…")
        concepts = predict_concepts(
            Path(args.stage1_ckpt), [data_dir / "test.pkl"],
            Path(args.image_root), args.batch_size, args.num_workers, device,
        )
        concept_source = "predicted"
    else:
        print("No --stage1_ckpt — using GT concepts (sanity-check mode)")
        concepts = gt_concepts
        concept_source = "gt"

    # ── Load models ───────────────────────────────────────────────────────────
    results: dict[str, dict] = {}

    if args.anfis_ckpt:
        print(f"\nLoading ANFIS C→Y: {args.anfis_ckpt}")
        anfis = FirstOrderANFISClassifier(N_CONCEPTS, N_CLASSES, num_rules=args.num_rules).to(device)
        anfis.load_state_dict(torch.load(args.anfis_ckpt, map_location=device))
        print("Extracting ANFIS gate strengths…")
        r = anfis_confidence(anfis, concepts, labels, device, args.batch_size)
        results["ANFIS"] = r
        print(f"  Accuracy: {r['correct'].mean()*100:.2f}%")
        print(f"  Gate range: [{r['gate_pred'].min():.4f}, {r['gate_pred'].max():.4f}]  "
              f"mean={r['gate_pred'].mean():.4f}")

    if args.linear_ckpt:
        print(f"\nLoading Linear C→Y: {args.linear_ckpt}")
        linear = ConceptClassifier(N_CONCEPTS, N_CLASSES).to(device)
        linear.load_state_dict(torch.load(args.linear_ckpt, map_location=device))
        print("Extracting linear softmax confidence…")
        r = linear_confidence(linear, concepts, labels, device, args.batch_size)
        results["Linear"] = r
        print(f"  Accuracy: {r['correct'].mean()*100:.2f}%")
        print(f"  Softmax max range: [{r['softmax_max'].min():.4f}, {r['softmax_max'].max():.4f}]  "
              f"mean={r['softmax_max'].mean():.4f}")

    if not results:
        raise ValueError("Provide at least one of --anfis_ckpt / --linear_ckpt")

    # ── Confidence signal per model ───────────────────────────────────────────
    # Primary signal: gate_pred for ANFIS, softmax_max for Linear
    conf_signals = {
        "ANFIS":  results["ANFIS"]["gate_pred"]   if "ANFIS"  in results else None,
        "Linear": results["Linear"]["softmax_max"] if "Linear" in results else None,
    }
    conf_signals = {k: v for k, v in conf_signals.items() if v is not None}

    # ── AUROC ─────────────────────────────────────────────────────────────────
    print("\n── AUROC (confidence as predictor of correctness) ──")
    auroc_scores = {}
    for name, conf in conf_signals.items():
        correct = results[name]["correct"]
        a = auroc(correct, conf)
        auroc_scores[name] = a
        print(f"  {name:10s}  AUROC = {a:.4f}")

    # Also compare ANFIS gate_max and Linear logit_gap as alternatives
    if "ANFIS" in results:
        a_max = auroc(results["ANFIS"]["correct"], results["ANFIS"]["gate_max"])
        print(f"  {'ANFIS(max)':10s}  AUROC = {a_max:.4f}  (max gate across all classes)")
    if "Linear" in results:
        a_gap = auroc(results["Linear"]["correct"], results["Linear"]["logit_gap"])
        print(f"  {'Linear(gap)':10s}  AUROC = {a_gap:.4f}  (top-1 minus top-2 logit)")

    # ── ECE ───────────────────────────────────────────────────────────────────
    print("\n── ECE (Expected Calibration Error, lower = better) ──")
    for name, conf in conf_signals.items():
        e = ece(results[name]["correct"], conf)
        print(f"  {name:10s}  ECE = {e:.4f}")

    # ── Selective prediction curve ────────────────────────────────────────────
    sp_data = {}
    for name, conf in conf_signals.items():
        cov, acc = selective_prediction_curve(results[name]["correct"], conf)
        sp_data[name] = (cov, acc)

    # ── Save CSV ──────────────────────────────────────────────────────────────
    # Per-sample results
    for name in results:
        r = results[name]
        conf_key = "gate_pred" if name == "ANFIS" else "softmax_max"
        csv_path = out_dir / f"confidence_{name.lower()}.csv"
        with open(csv_path, "w", newline="") as f:
            import csv as csv_mod
            w = csv_mod.DictWriter(f, fieldnames=["pred", "correct", "confidence"])
            w.writeheader()
            for i in range(N):
                w.writerow({
                    "pred":       int(r["preds"][i]),
                    "correct":    int(r["correct"][i]),
                    "confidence": float(r[conf_key][i]),
                })
        print(f"\nSaved {csv_path}")

    # Selective prediction curve
    sp_path = out_dir / "selective_prediction.csv"
    with open(sp_path, "w", newline="") as f:
        import csv as csv_mod
        fieldnames = ["coverage"] + [f"{n}_acc" for n in sp_data]
        w = csv_mod.DictWriter(f, fieldnames)
        w.writeheader()
        n_pts = len(next(iter(sp_data.values()))[0])
        for i in range(n_pts):
            row = {"coverage": sp_data[list(sp_data.keys())[0]][0][i]}
            for name in sp_data:
                row[f"{name}_acc"] = sp_data[name][1][i]
            w.writerow(row)
    print(f"Saved {sp_path}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    try:
        import matplotlib.pyplot as plt
        from sklearn.metrics import roc_curve

        colors = {"ANFIS": "#3a7ebf", "Linear": "#e07b39"}
        n_plots = 2 + len(conf_signals)   # SP curve + calibration per model + ROC curves
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # ── (1) Selective prediction curve ────────────────────────────────────
        ax = axes[0]
        for name, (cov, acc) in sp_data.items():
            label = (f"ANFIS (gate, AUROC={auroc_scores.get('ANFIS', 0):.3f})"
                     if name == "ANFIS" else
                     f"Linear (softmax, AUROC={auroc_scores.get('Linear', 0):.3f})")
            ax.plot(cov * 100, acc, color=colors.get(name, "gray"),
                    linewidth=2, label=label)
        ax.set_xlabel("Coverage (%)", fontsize=11)
        ax.set_ylabel("Accuracy on retained samples (%)", fontsize=11)
        ax.set_title("Selective Prediction\n(abstain on low-confidence examples)", fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.set_xlim(0, 100)

        # ── (2) ROC curves ────────────────────────────────────────────────────
        ax = axes[1]
        for name, conf in conf_signals.items():
            fpr, tpr, _ = roc_curve(results[name]["correct"], conf)
            a = auroc_scores.get(name, 0)
            ax.plot(fpr, tpr, color=colors.get(name, "gray"),
                    linewidth=2, label=f"{name} (AUC={a:.3f})")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.4)
        ax.set_xlabel("False Positive Rate", fontsize=11)
        ax.set_ylabel("True Positive Rate", fontsize=11)
        ax.set_title("ROC: Confidence as Correctness Predictor", fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.4)

        # ── (3) Reliability diagram (calibration) ─────────────────────────────
        ax = axes[2]
        ax.plot([0, 1], [0, 100], "k--", linewidth=1, alpha=0.4, label="Perfect calibration")
        for name, conf in conf_signals.items():
            _, mean_c, mean_a, _ = calibration_curve(results[name]["correct"], conf)
            e = ece(results[name]["correct"], conf)
            ax.plot(mean_c, mean_a, "o-", color=colors.get(name, "gray"),
                    linewidth=2, markersize=6, label=f"{name} (ECE={e:.3f})")
        ax.set_xlabel("Mean confidence in bin", fontsize=11)
        ax.set_ylabel("Accuracy in bin (%)", fontsize=11)
        ax.set_title("Reliability Diagram\n(well-calibrated → close to diagonal)", fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.set_xlim(0, 1); ax.set_ylim(0, 100)

        fig.suptitle(
            f"ANFIS gate strength vs Linear softmax confidence  "
            f"(concepts: {concept_source})",
            fontsize=12, fontweight="bold",
        )
        fig.tight_layout()
        plot_path = out_dir / "confidence_comparison.png"
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        print(f"Saved {plot_path}")
        plt.close(fig)

    except ImportError as e:
        print(f"Plotting skipped ({e})")

    # ── Final summary ─────────────────────────────────────────────────────────
    print("\n══ Summary ══════════════════════════════════════════")
    for name in results:
        conf_key = "gate_pred" if name == "ANFIS" else "softmax_max"
        conf     = results[name][conf_key]
        correct  = results[name]["correct"]
        a  = auroc_scores.get(name, float("nan"))
        e  = ece(correct, conf)
        print(f"  {name:10s}  acc={correct.mean()*100:.2f}%  "
              f"AUROC={a:.4f}  ECE={e:.4f}  "
              f"mean_conf={conf.mean():.4f}")
    print("═════════════════════════════════════════════════════")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Confidence calibration: ANFIS gate strength vs Linear softmax"
    )
    p.add_argument("--stage1_ckpt",  default="",
                   help="Stage-1 ConceptPredictor checkpoint (omit to use GT concepts)")
    p.add_argument("--linear_ckpt",  default="",
                   help="Trained ConceptClassifier state_dict")
    p.add_argument("--anfis_ckpt",   default="",
                   help="Trained FirstOrderANFISClassifier state_dict")
    p.add_argument("--num_rules",    type=int, default=1)
    p.add_argument("--data_dir",     default="data/class_attr_data_10")
    p.add_argument("--image_root",   default="data/CUB_200_2011")
    p.add_argument("--out_dir",      default="outputs/eval/confidence")
    p.add_argument("--batch_size",   type=int, default=64)
    p.add_argument("--num_workers",  type=int, default=4)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
