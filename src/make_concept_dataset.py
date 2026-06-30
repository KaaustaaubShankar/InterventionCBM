"""
make_concept_dataset.py — Cache predicted concept vectors from a trained stage-1 model.

Runs the trained ConceptPredictor (X → C) on each split and saves the outputs
to disk so all downstream experiments (C→Y training, TTI, eval) can reuse the
same frozen predictions without repeating inference.

Outputs per split (train / val / test):
    concept_probs.pt    — σ(logits),  shape [N, 112],  float32
    concept_logits.pt   — raw logits, shape [N, 112],  float32
    class_labels.pt     — GT class,   shape [N],        int64
    gt_concepts.pt      — GT binary,  shape [N, 112],   float32

Also writes summary.json with per-split concept accuracy.

Usage:
    python src/make_concept_dataset.py \\
        --stage1_ckpt outputs/exp1/seed_1_linear/stage1/best_model_1.pth \\
        --out_dir     outputs/exp1/concept_dataset

    # Custom splits (e.g. only test)
    python src/make_concept_dataset.py \\
        --stage1_ckpt outputs/exp1/seed_1_linear/stage1/best_model_1.pth \\
        --out_dir     outputs/exp1/concept_dataset \\
        --splits test
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from data import (
    N_CONCEPTS, DEFAULT_CLASS_CERT_LABELS_PATH, DEFAULT_CLASS_CERT_112_LABELS_PATH,
    build_transform, load_data, parse_concept_indices,
    is_native_subset_source, class_cert_subset,
)
from model import ConceptPredictor

# Always use the eval (center-crop) transform for inference, regardless of split.
# load_data detects "train" in the filename and would otherwise apply random crop +
# color jitter + flip to the train split, producing stochastic and degraded outputs.
EVAL_TRANSFORM = build_transform(is_train=False)


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(
    model: ConceptPredictor,
    loader,
    device: torch.device,
    col_idx: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Return logits, probs, class labels, and GT concepts for every sample.

    ``col_idx`` (Exp 9): slice the GT concepts to the bottleneck subset so the
    cached GT lines up with the model's (already-subset) predictions.
    """
    model.eval()

    all_logits, all_probs, all_class, all_gt = [], [], [], []

    for images, class_labels, attr_labels in loader:
        images      = images.to(device, non_blocking=True)
        logits      = model(images)                    # (B, K)
        probs       = torch.sigmoid(logits).cpu()
        if col_idx is not None:
            attr_labels = attr_labels.index_select(1, col_idx)
        all_logits.append(logits.cpu())
        all_probs.append(probs)
        all_class.append(class_labels)                 # already cpu
        all_gt.append(attr_labels)

    return {
        "concept_logits": torch.cat(all_logits),       # [N, K]
        "concept_probs":  torch.cat(all_probs),        # [N, K]
        "class_labels":   torch.cat(all_class),        # [N]
        "gt_concepts":    torch.cat(all_gt),           # [N, K]
    }


def concept_accuracy(probs: torch.Tensor, gt: torch.Tensor) -> float:
    """Mean binary accuracy across all concepts and samples (%)."""
    preds = (probs >= 0.5).float()
    return (preds == gt).float().mean().item() * 100.0


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── load model ────────────────────────────────────────────────────────
    ckpt_path = Path(args.stage1_ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # Native-subset sources (Exp 10 class_cert_*) return the 22-d GT vector
    # already, so the cached GT is NOT sliced (col_idx=None); the subset is read
    # from the label file only to size the predictor head and record metadata.
    native = is_native_subset_source(args.concept_label_source)
    if native:
        if args.concept_indices.strip():
            raise SystemExit(
                "--concept_indices must NOT be set with a class_cert_* source.")
        subset = class_cert_subset(args.class_cert_labels_path)
    else:
        subset = parse_concept_indices(args.concept_indices)
    num_concepts = len(subset)
    col_idx      = None if native else torch.tensor(subset, dtype=torch.long)

    model = ConceptPredictor(num_concepts=num_concepts, pretrained=False).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    print(f"Loaded stage-1 checkpoint: {ckpt_path}")
    if num_concepts != N_CONCEPTS:
        print(f"Concept bottleneck subset: {num_concepts}/{N_CONCEPTS} cols → {subset}")
    print()

    # ── output directory ──────────────────────────────────────────────────
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_dir   = Path(args.data_dir)
    image_root = Path(args.image_root)

    summary: dict[str, dict] = {}

    # ── process each split ────────────────────────────────────────────────
    for split in args.splits:
        pkl_path = data_dir / f"{split}.pkl"
        if not pkl_path.exists():
            print(f"  Skipping '{split}' — {pkl_path} not found.")
            continue

        print(f"── {split} ──────────────────────────────────────────────")
        t0 = time.time()

        loader = load_data(
            pkl_paths=[pkl_path],
            image_root=image_root,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            transform=EVAL_TRANSFORM,
            shuffle=False,      # deterministic order
            drop_last=False,    # keep every sample (load_data would else drop the train split's last batch)
            concept_label_source=args.concept_label_source,
            class_cert_labels_path=args.class_cert_labels_path,
            class_cert_112_labels_path=args.class_cert_112_labels_path,
        )

        tensors = run_inference(model, loader, device, col_idx)

        # ── save tensors ──────────────────────────────────────────────────
        split_dir = out_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)

        torch.save(tensors["concept_probs"],  split_dir / "concept_probs.pt")
        torch.save(tensors["concept_logits"], split_dir / "concept_logits.pt")
        torch.save(tensors["class_labels"],   split_dir / "class_labels.pt")
        torch.save(tensors["gt_concepts"],    split_dir / "gt_concepts.pt")

        # ── per-split stats ───────────────────────────────────────────────
        n      = tensors["class_labels"].shape[0]
        c_acc  = concept_accuracy(tensors["concept_probs"], tensors["gt_concepts"])
        elapsed = time.time() - t0

        summary[split] = {
            "n_samples":    n,
            "concept_acc":  round(c_acc, 4),
        }

        print(f"  samples={n}  concept_acc={c_acc:.2f}%  ({elapsed:.1f}s)")
        print(f"  saved to {split_dir}/\n")

    # ── write summary ─────────────────────────────────────────────────────
    summary_path = out_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump({"checkpoint": str(ckpt_path),
                   "n_concepts": num_concepts,
                   "concept_indices": subset,
                   "splits": summary}, f, indent=2)
    print(f"Summary written to {summary_path}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Cache stage-1 concept predictions to disk for all splits")

    p.add_argument("--stage1_ckpt", required=True,
                   help="Path to trained ConceptPredictor state_dict (.pth)")
    p.add_argument("--out_dir",     required=True,
                   help="Directory to write concept tensors into "
                        "(one sub-folder per split)")
    p.add_argument("--data_dir",    default="data/class_attr_data_10",
                   help="Directory containing train/val/test pkl files")
    p.add_argument("--image_root",  default="data/CUB_200_2011",
                   help="Local CUB_200_2011 directory")
    p.add_argument("--splits",      nargs="+", default=["train", "val", "test"],
                   choices=["train", "val", "test"],
                   help="Which splits to process (default: all three)")
    p.add_argument("--concept_label_source", default="class",
                   choices=["class", "instance_hard", "instance_soft",
                            "class_cert_soft", "class_cert_hard", "class_cert_shuffled",
                            "class_cert_soft_112", "class_cert_hard_112", "class_cert_shuffled_112"],
                   help="Which GT concept labels to cache (Exp 5 evaluates "
                        "against instance_hard; Exp 10 against class_cert_hard; "
                        "Exp 11 against class_cert_hard_112).")
    p.add_argument("--class_cert_labels_path", default=DEFAULT_CLASS_CERT_LABELS_PATH,
                   help="Path to the Exp 10 class_cert label table.")
    p.add_argument("--class_cert_112_labels_path", default=DEFAULT_CLASS_CERT_112_LABELS_PATH,
                   help="Path to the Exp 11 112-d class_cert label table.")
    p.add_argument("--concept_indices", default="",
                   help="Comma-separated 0-indexed columns into the 112-vector "
                        "matching the Stage-1 bottleneck (Exp 9: the 22 cols). "
                        "Empty = all 112 (default).")
    p.add_argument("--batch_size",  type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)

    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
