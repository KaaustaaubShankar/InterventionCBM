"""
eval_sequential.py — Full sequential pipeline evaluation.

Runs the complete X → C → Y pipeline on the test set and compares:
  - Linear C→Y   on predicted concepts  (sequential model)
  - ANFIS  C→Y   on predicted concepts  (sequential model)
  - Linear C→Y   on GT concepts         (independent upper bound)
  - ANFIS  C→Y   on GT concepts         (independent upper bound)

Also reports concept prediction accuracy so you can see how much of the
task-accuracy gap comes from concept noise vs. classifier capacity.

Usage:
    python src/eval_sequential.py \\
        --stage1_ckpt  outputs/independent/seed_1/stage1/best_model_1.pth \\
        --linear_ckpt  outputs/independent/seed_1/stage2/best_model_1.pth \\
        --anfis_ckpt   outputs/independent/seed_1/stage2/best_model_1.pth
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
from data  import (
    N_CLASSES, N_CONCEPTS, CLASS_CERT_SOURCES, DEFAULT_CLASS_CERT_LABELS_PATH,
    DEFAULT_CLASS_CERT_112_LABELS_PATH,
    load_data, parse_concept_indices, is_native_subset_source, class_cert_subset,
    load_class_cert_labels,
)


# ─────────────────────────────────────────────────────────────────────────────
# Data helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_gt(
    pkl_paths: list[Path],
    concept_label_source: str = "class",
    instance_labels_path: str | Path = "data/instance_concepts/instance_labels.pt",
    class_cert_labels_path: str | Path = DEFAULT_CLASS_CERT_LABELS_PATH,
    class_cert_112_labels_path: str | Path = DEFAULT_CLASS_CERT_112_LABELS_PATH,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load GT concepts + class labels in pkl order.

    concept_label_source selects class-level (default, 112-d), per-image instance
    labels (Exp 5, 112-d), or native 22-d class_cert_* (Exp 10). For Exp 5
    concept accuracy is scored against "instance_hard"; for Exp 10 against
    "class_cert_hard".
    """
    from data import CLASS_CERT_112_SOURCES, load_class_cert_112_labels
    table = None
    if concept_label_source in CLASS_CERT_SOURCES:
        table = {int(k): v for k, v in
                 load_class_cert_labels(class_cert_labels_path, concept_label_source).items()}
    elif concept_label_source in CLASS_CERT_112_SOURCES:
        table = {int(k): v for k, v in
                 load_class_cert_112_labels(class_cert_112_labels_path, concept_label_source).items()}
    elif concept_label_source != "class":
        regime = concept_label_source.replace("instance_", "")
        blob = torch.load(instance_labels_path)
        table = {int(k): v for k, v in blob[regime].items()}

    concepts, labels = [], []
    for p in pkl_paths:
        with open(p, "rb") as f:
            data = pickle.load(f)
        for rec in data:
            if table is not None:
                concepts.append(table[int(rec["id"])])   # tensor (class_cert) or list (instance)
            else:
                concepts.append(rec["attribute_label"])  # list
            labels.append(rec["class_label"])
    # Elements may be lists (class/instance) or tensors (class_cert); normalize both.
    concepts_t = torch.stack([torch.as_tensor(c, dtype=torch.float32) for c in concepts])
    return concepts_t, torch.tensor(labels, dtype=torch.long)


@torch.no_grad()
def predict_concepts(
    ckpt: Path,
    pkl_paths: list[Path],
    image_root: Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    num_concepts: int = N_CONCEPTS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run Stage-1 on images; return (sigmoid_probs [N,K], class_labels [N])."""
    model = ConceptPredictor(num_concepts=num_concepts, pretrained=False).to(device)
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

def load_linear(ckpt: Path, device: torch.device, hidden_dim: int = 0,
                num_concepts: int = N_CONCEPTS):
    if hidden_dim > 0:
        m = MLPClassifier(num_concepts, hidden_dim, N_CLASSES).to(device)
    else:
        m = ConceptClassifier(num_concepts, N_CLASSES).to(device)
    m.load_state_dict(torch.load(ckpt, map_location=device))
    return m


def load_anfis(ckpt: Path, num_rules: int, device: torch.device,
               num_concepts: int = N_CONCEPTS) -> FirstOrderANFISClassifier:
    m = FirstOrderANFISClassifier(num_concepts, N_CLASSES, num_rules=num_rules).to(device)
    m.load_state_dict(torch.load(ckpt, map_location=device))
    return m


def load_dcnfis(ckpt: Path, num_rules: int, device: torch.device,
                num_concepts: int = N_CONCEPTS,
                aggregation: str = "logsumexp") -> DCNFISClassifier:
    m = DCNFISClassifier(num_concepts, N_CLASSES, num_rules=num_rules,
                         aggregation=aggregation).to(device)
    m.load_state_dict(torch.load(ckpt, map_location=device))
    return m


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def top1_acc(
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


def concept_accuracy(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """Binary accuracy of predicted vs GT concepts (both thresholded at 0.5).

    GT is binarized so a soft GT source (instance_soft) still yields a valid
    binary accuracy (soft >= 0.5 recovers the hard presence label).
    """
    return ((pred >= 0.5).float() == (gt >= 0.5).float()).float().mean().item() * 100.0


def per_concept_accuracy(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Per-concept binary accuracy; returns tensor of shape [112]."""
    return ((pred >= 0.5).float() == (gt >= 0.5).float()).float().mean(dim=0) * 100.0


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(args: argparse.Namespace) -> None:
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path(args.data_dir)

    # Native-subset sources (Exp 10 class_cert_*) are already 22-d, so GT is not
    # sliced; otherwise GT is the 112-vector restricted to the bottleneck subset.
    native = is_native_subset_source(args.concept_label_source)
    if native:
        if args.concept_indices.strip():
            raise SystemExit(
                "--concept_indices must NOT be set with a class_cert_* source.")
        subset = class_cert_subset(args.class_cert_labels_path)
    else:
        subset = parse_concept_indices(args.concept_indices)
    num_concepts = len(subset)
    col_idx      = torch.tensor(subset, dtype=torch.long)

    # ── GT concepts + labels ──────────────────────────────────────────────────
    print(f"Loading ground-truth test concepts (source={args.concept_label_source})…")
    gt_concepts, gt_labels = load_gt(
        [data_dir / "test.pkl"], args.concept_label_source,
        class_cert_labels_path=args.class_cert_labels_path,
        class_cert_112_labels_path=args.class_cert_112_labels_path)
    if not native:
        gt_concepts = gt_concepts.index_select(1, col_idx)   # restrict to the bottleneck subset
    N = gt_concepts.shape[0]
    print(f"  {N} test samples"
          + (f"  |  concept subset: {num_concepts}/{N_CONCEPTS}" if num_concepts != N_CONCEPTS else "")
          + "\n")

    # ── Predicted concepts ────────────────────────────────────────────────────
    print("Running Stage-1 inference on test images…")
    pred_concepts, _ = predict_concepts(
        Path(args.stage1_ckpt), [data_dir / "test.pkl"],
        Path(args.image_root), args.batch_size, args.num_workers, device, num_concepts,
    )

    c_acc = concept_accuracy(pred_concepts, gt_concepts)
    print(f"  Concept accuracy (mean binary): {c_acc:.2f}%\n")

    # ── Load C→Y models ───────────────────────────────────────────────────────
    cy_models: dict[str, nn.Module] = {}
    if args.linear_ckpt:
        cy_models["Linear"] = load_linear(Path(args.linear_ckpt), device, args.linear_hidden_dim, num_concepts)
    if args.anfis_ckpt:
        cy_models["ANFIS"] = load_anfis(Path(args.anfis_ckpt), args.num_rules, device, num_concepts)
    if args.dcnfis_ckpt:
        dcnfis_rules = args.dcnfis_num_rules if args.dcnfis_num_rules > 0 else args.num_rules
        cy_models["DCNFIS"] = load_dcnfis(Path(args.dcnfis_ckpt), dcnfis_rules, device, num_concepts,
                                          aggregation=args.dcnfis_aggregation)
    if not cy_models:
        raise ValueError("Provide at least one of --linear_ckpt / --anfis_ckpt / --dcnfis_ckpt")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    print("=" * 60)
    print(f"{'Model':<12}  {'Concept src':<16}  {'Test acc':>10}")
    print("-" * 60)

    results = {}
    for name, model in cy_models.items():
        acc_pred = top1_acc(model, pred_concepts, gt_labels, device)
        acc_gt   = top1_acc(model, gt_concepts,   gt_labels, device)
        results[name] = {"predicted": acc_pred, "gt": acc_gt}
        print(f"{name:<12}  {'predicted':<16}  {acc_pred:>9.2f}%")
        print(f"{name:<12}  {'GT (upper bd)':<16}  {acc_gt:>9.2f}%")
        print(f"{'':12}  {'gap':<16}  {acc_gt - acc_pred:>+9.2f}pp")
        print()

    print("=" * 60)

    # Gap between each fuzzy model and the Linear baseline on predicted concepts
    for fuzzy in ("ANFIS", "DCNFIS"):
        if "Linear" in results and fuzzy in results:
            delta = results[fuzzy]["predicted"] - results["Linear"]["predicted"]
            print(f"\n{fuzzy} vs Linear on predicted concepts: {delta:+.2f}pp")
            delta_gt = results[fuzzy]["gt"] - results["Linear"]["gt"]
            print(f"{fuzzy} vs Linear on GT concepts:         {delta_gt:+.2f}pp")

    # ── Per-concept accuracy breakdown ────────────────────────────────────────
    per_c = per_concept_accuracy(pred_concepts, gt_concepts)
    worst_k  = per_c.argsort()[:10]
    best_k   = per_c.argsort(descending=True)[:10]
    print(f"\nWorst-predicted concepts (Stage-1):")
    for idx in worst_k:
        print(f"  concept {idx.item():3d}:  {per_c[idx].item():.1f}%")
    print(f"\nBest-predicted concepts (Stage-1):")
    for idx in best_k:
        print(f"  concept {idx.item():3d}:  {per_c[idx].item():.1f}%")

    # ── Save results ──────────────────────────────────────────────────────────
    summary = {
        "concept_accuracy": round(c_acc, 4),
        "models": {
            name: {
                "predicted_concepts_acc": round(v["predicted"], 4),
                "gt_concepts_acc":        round(v["gt"],        4),
                "gap_pp":                 round(v["gt"] - v["predicted"], 4),
            }
            for name, v in results.items()
        },
        "per_concept_accuracy": per_c.tolist(),
    }
    out_path = out_dir / "sequential_eval.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_path}")

    # ── Bar chart ──────────────────────────────────────────────────────────────
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

        # Left: predicted vs GT accuracy per model
        ax = axes[0]
        model_names = list(results.keys())
        x = np.arange(len(model_names))
        w = 0.35
        pred_accs = [results[n]["predicted"] for n in model_names]
        gt_accs   = [results[n]["gt"]        for n in model_names]

        ax.bar(x - w/2, pred_accs, w, label="Predicted concepts", color="#3a7ebf", alpha=0.85)
        ax.bar(x + w/2, gt_accs,   w, label="GT concepts (upper bd)", color="#5ab55a", alpha=0.85)
        for i, (p, g) in enumerate(zip(pred_accs, gt_accs)):
            ax.text(i - w/2, p + 0.5, f"{p:.1f}%", ha="center", va="bottom", fontsize=9)
            ax.text(i + w/2, g + 0.5, f"{g:.1f}%", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels(model_names, fontsize=11)
        ax.set_ylabel("Test accuracy (%)", fontsize=11)
        ax.set_title("Class accuracy: predicted vs GT concepts", fontsize=11)
        ax.legend(fontsize=9); ax.set_ylim(0, max(gt_accs) * 1.12)
        ax.grid(axis="y", linestyle="--", alpha=0.5)

        # Right: per-concept accuracy histogram
        ax2 = axes[1]
        ax2.hist(per_c.numpy(), bins=20, color="#888", edgecolor="white", alpha=0.85)
        ax2.axvline(c_acc, color="red", linestyle="--", linewidth=1.5,
                    label=f"Mean = {c_acc:.1f}%")
        ax2.set_xlabel("Per-concept binary accuracy (%)", fontsize=11)
        ax2.set_ylabel("Number of concepts", fontsize=11)
        ax2.set_title("Stage-1 concept prediction accuracy", fontsize=11)
        ax2.legend(fontsize=9)
        ax2.grid(axis="y", linestyle="--", alpha=0.5)

        fig.suptitle("Sequential Pipeline Evaluation", fontsize=13, fontweight="bold")
        fig.tight_layout()
        plot_path = out_dir / "sequential_eval.png"
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        print(f"Saved {plot_path}")
        plt.close(fig)

    except ImportError:
        print("matplotlib not found — skipping plot")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Sequential pipeline evaluation: predicted concepts → C→Y models")
    p.add_argument("--stage1_ckpt",  required=True,
                   help="Trained ConceptPredictor state_dict (Stage 1)")
    p.add_argument("--linear_ckpt",  default="",
                   help="Trained ConceptClassifier (linear or MLP) state_dict")
    p.add_argument("--linear_hidden_dim", type=int, default=0,
                   help="Hidden dim of linear checkpoint (0 = plain linear, e.g. 512 for large MLP)")
    p.add_argument("--anfis_ckpt",   default="",
                   help="Trained FirstOrderANFISClassifier state_dict")
    p.add_argument("--num_rules",    type=int, default=1,
                   help="ANFIS rules per class (must match checkpoint)")
    p.add_argument("--dcnfis_ckpt",  default="",
                   help="Trained DCNFISClassifier state_dict")
    p.add_argument("--dcnfis_num_rules", type=int, default=-1,
                   help="DCNFIS rules per class (must match checkpoint; "
                        "default -1 = reuse --num_rules)")
    p.add_argument("--dcnfis_aggregation", default="logsumexp",
                   choices=["logsumexp", "weighted_avg"],
                   help="Must match how the DCNFIS checkpoint was trained")
    p.add_argument("--data_dir",     default="data/class_attr_data_10")
    p.add_argument("--image_root",   default="data/CUB_200_2011")
    p.add_argument("--concept_label_source", default="class",
                   choices=["class", "instance_hard", "instance_soft",
                            "class_cert_soft", "class_cert_hard", "class_cert_shuffled",
                            "class_cert_soft_112", "class_cert_hard_112", "class_cert_shuffled_112"],
                   help="GT concept labels for concept-accuracy scoring "
                        "(Exp 5: instance_hard; Exp 10: class_cert_hard; "
                        "Exp 11: class_cert_hard_112).")
    p.add_argument("--class_cert_labels_path", default=DEFAULT_CLASS_CERT_LABELS_PATH,
                   help="Path to the Exp 10 class_cert label table.")
    p.add_argument("--class_cert_112_labels_path", default=DEFAULT_CLASS_CERT_112_LABELS_PATH,
                   help="Path to the Exp 11 112-d class_cert label table.")
    p.add_argument("--concept_indices", default="",
                   help="Comma-separated 0-indexed columns into the 112-vector "
                        "matching the Stage-1/Stage-2 bottleneck (Exp 9: the 22 "
                        "cols). Empty = all 112 (default).")
    p.add_argument("--out_dir",      default="outputs/sequential_eval")
    p.add_argument("--batch_size",   type=int, default=64)
    p.add_argument("--num_workers",  type=int, default=4)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
