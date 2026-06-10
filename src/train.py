"""
train.py — Joint CBM (sigmoid bottleneck) training script.

Replicates the exact settings from the original CBM paper's Joint experiment:

  python3 src/experiments.py cub Joint --seed 1 -ckpt 1 \\
      -e 1000 -optimizer sgd -pretrained -use_aux -use_attr \\
      -weighted_loss multiple -n_attributes 112 \\
      -attr_loss_weight 0.01 -normalize_loss \\
      -b 64 -weight_decay 0.0004 -lr 0.001 -scheduler_step 1000 -end2end

  Optimizer : SGD, momentum=0.9, weight_decay=0.0004
  LR        : 0.001, StepLR(step=1000, gamma=0.1), stop at stop_epoch
  Loss      : CrossEntropy (task) + λ·Σ BCEWithLogitsLoss_k (concepts, per-concept
              imbalance weights), normalised by (1 + λ·K)
              aux branch weighted 0.4 vs 1.0 for main branch
  Data      : train+val → test  (matches -ckpt 1 in original; default here)
  Epochs    : up to 1000 with two early-stopping guards
  Ckpt      : best_model_{seed}.pth saved on every val-acc improvement

Usage (paper defaults — trains on train+val, evaluates on test):
    python src/train.py --seed 1

Usage (dev mode — trains on train, evaluates on val):
    python src/train.py --seed 1 --no_trainval

Usage (ANFIS C→Y):
    python src/train.py --classifier anfis --num_rules 1 --seed 1
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# project imports
import sys
sys.path.insert(0, str(Path(__file__).parent))

from data import N_CLASSES, N_CONCEPTS, find_class_imbalance, load_data
from model import JointCBM

# ── constants matching the original repo ─────────────────────────────────────
MIN_LR = 1e-4
LR_DECAY_SIZE = 0.1   # gamma for StepLR


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class AverageMeter:
    """Tracks a running mean over scalar values."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.sum += val * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / self.count if self.count > 0 else 0.0


def top1_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Returns top-1 accuracy as a percentage (0–100)."""
    preds = logits.argmax(dim=1)
    return (preds == labels).float().mean().item() * 100.0


def binary_accuracy(concept_probs: torch.Tensor, attr_labels: torch.Tensor) -> float:
    """Mean per-concept binary accuracy as a percentage (0–100)."""
    preds = (concept_probs >= 0.5).float()
    return (preds == attr_labels).float().mean().item() * 100.0


# ─────────────────────────────────────────────────────────────────────────────
# Loss builder
# ─────────────────────────────────────────────────────────────────────────────

def build_concept_weights(
    imbalance_weights: list[float],
    device: torch.device,
) -> torch.Tensor:
    """Per-concept positive-class weights as a (K,) tensor for vectorised BCE."""
    return torch.tensor(imbalance_weights, dtype=torch.float32, device=device)


def concept_bce(
    logits: torch.Tensor,   # (B, K)
    labels: torch.Tensor,   # (B, K)
    weights: torch.Tensor,  # (K,)
) -> torch.Tensor:
    """Vectorised equivalent of Σ_k BCEWithLogitsLoss(weight=w_k)(logits[:,k], labels[:,k]).

    Matches the original per-concept weighted loss without a Python loop:
      raw (B, K) → weight-scale each concept → mean over batch → sum over concepts.
    """
    raw = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")  # (B, K)
    return (raw * weights).mean(dim=0).sum()  # scalar


def compute_loss(
    out: dict[str, torch.Tensor],
    class_labels: torch.Tensor,
    attr_labels: torch.Tensor,
    task_criterion: nn.CrossEntropyLoss,
    concept_weights: torch.Tensor,  # (K,)
    attr_loss_weight: float,
    normalize_loss: bool,
    is_training: bool,
) -> torch.Tensor:
    """Compute the total joint loss.

    During training:
        L = (1.0 * L_task_main + 0.4 * L_task_aux)
          + λ * (1.0 * L_concept_main + 0.4 * L_concept_aux)

    With normalize_loss:
        L = L / (1 + λ * K)

    During eval (no aux):
        L = L_task_main + λ * L_concept_main
    """
    K = concept_weights.shape[0]

    # ── task loss ─────────────────────────────────────────────────────────
    l_task = task_criterion(out["class_logits"], class_labels)
    if is_training and "aux_class_logits" in out:
        l_task = l_task + 0.4 * task_criterion(out["aux_class_logits"], class_labels)

    # ── concept loss (fully vectorised — no Python loop) ──────────────────
    l_concepts = torch.tensor(0.0, device=class_labels.device)
    if attr_loss_weight > 0:
        l_concepts = concept_bce(out["concept_logits"], attr_labels, concept_weights)
        if is_training and "aux_concept_logits" in out:
            l_concepts = l_concepts + 0.4 * concept_bce(
                out["aux_concept_logits"], attr_labels, concept_weights
            )
        l_concepts = attr_loss_weight * l_concepts

    total = l_task + l_concepts
    if normalize_loss:
        total = total / (1.0 + attr_loss_weight * K)
    return total


# ─────────────────────────────────────────────────────────────────────────────
# One epoch
# ─────────────────────────────────────────────────────────────────────────────

def run_epoch(
    model: JointCBM,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    task_criterion: nn.CrossEntropyLoss,
    concept_weights: torch.Tensor,
    attr_loss_weight: float,
    normalize_loss: bool,
    device: torch.device,
    is_training: bool,
) -> dict[str, float]:
    """Run one train or eval epoch.

    Returns a dict with keys: loss, class_acc, concept_acc.
    """
    if is_training:
        model.train()
    else:
        model.eval()

    loss_meter = AverageMeter()
    class_acc_meter = AverageMeter()
    concept_acc_meter = AverageMeter()

    ctx = torch.enable_grad() if is_training else torch.no_grad()
    with ctx:
        for images, class_labels, attr_labels in loader:
            images = images.to(device, non_blocking=True)
            class_labels = class_labels.to(device, non_blocking=True)
            attr_labels = attr_labels.to(device, non_blocking=True)

            out = model(images)

            loss = compute_loss(
                out, class_labels, attr_labels,
                task_criterion, concept_weights,
                attr_loss_weight, normalize_loss,
                is_training=is_training,
            )

            if is_training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            B = images.size(0)
            loss_meter.update(loss.item(), B)
            class_acc_meter.update(top1_accuracy(out["class_logits"], class_labels), B)
            concept_acc_meter.update(
                binary_accuracy(out["concept_probs"], attr_labels), B
            )

    return {
        "loss": loss_meter.avg,
        "class_acc": class_acc_meter.avg,
        "concept_acc": concept_acc_meter.avg,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main training loop
# ─────────────────────────────────────────────────────────────────────────────

def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── output directory ──────────────────────────────────────────────────
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Save args for reproducibility
    with open(log_dir / "args.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    # ── data ──────────────────────────────────────────────────────────────
    data_dir = Path(args.data_dir)
    image_root = Path(args.image_root)

    # -ckpt 1 in the original paper = train on train+val, evaluate on test.
    # This is the default here (use_trainval=True) to match paper results.
    if args.use_trainval:
        train_pkls = [data_dir / "train.pkl", data_dir / "val.pkl"]
        eval_pkls  = [data_dir / "test.pkl"]
        split_desc = "train+val → test  (paper mode)"
    else:
        train_pkls = [data_dir / "train.pkl"]
        eval_pkls  = [data_dir / "val.pkl"]
        split_desc = "train → val  (dev mode)"

    print(f"  data split : {split_desc}")

    train_loader = load_data(
        pkl_paths=train_pkls,
        image_root=image_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    val_loader = load_data(
        pkl_paths=eval_pkls,
        image_root=image_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # ── loss ──────────────────────────────────────────────────────────────
    imbalance_weights = find_class_imbalance(data_dir / "train.pkl")
    task_criterion = nn.CrossEntropyLoss()
    concept_weights = build_concept_weights(imbalance_weights, device)

    # ── model ─────────────────────────────────────────────────────────────
    model = JointCBM(
        num_concepts=N_CONCEPTS,
        num_classes=N_CLASSES,
        pretrained=True,
        freeze_backbone=args.freeze_backbone,
        classifier_kind=args.classifier,
        num_rules=args.num_rules,
    ).to(device)

    # ── optimizer ─────────────────────────────────────────────────────────
    optimizer = torch.optim.SGD(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        momentum=0.9,
        weight_decay=args.weight_decay,
    )

    # ── LR schedule ───────────────────────────────────────────────────────
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=args.scheduler_step,
        gamma=LR_DECAY_SIZE,
    )
    # Epoch beyond which no further LR decay is applied
    stop_epoch = (
        int(math.log(MIN_LR / args.lr) / math.log(LR_DECAY_SIZE))
        * args.scheduler_step
    )
    print(f"LR decay stops at epoch {stop_epoch}")

    # ── metrics CSV ───────────────────────────────────────────────────────
    csv_path = log_dir / "metrics.csv"
    csv_file = open(csv_path, "w", newline="")
    csv_writer = csv.DictWriter(csv_file, fieldnames=[
        "epoch", "lr",
        "train_loss", "train_class_acc", "train_concept_acc",
        "val_loss",   "val_class_acc",   "val_concept_acc",
        "best_val_epoch",
    ])
    csv_writer.writeheader()

    # ── training loop ─────────────────────────────────────────────────────
    best_val_acc = 0.0
    best_val_epoch = -1

    print(f"\nStarting training — up to {args.epochs} epochs")
    print(f"  classifier : {args.classifier}")
    print(f"  attr_loss_weight: {args.attr_loss_weight}  normalize_loss: {args.normalize_loss}")
    print(f"  lr={args.lr}  wd={args.weight_decay}  batch={args.batch_size}\n")

    for epoch in range(args.epochs):
        t0 = time.time()

        # ── train ─────────────────────────────────────────────────────────
        train_metrics = run_epoch(
            model, train_loader, optimizer,
            task_criterion, concept_weights,
            args.attr_loss_weight, args.normalize_loss,
            device, is_training=True,
        )

        # ── val ───────────────────────────────────────────────────────────
        val_metrics = run_epoch(
            model, val_loader, None,
            task_criterion, concept_weights,
            args.attr_loss_weight, args.normalize_loss,
            device, is_training=False,
        )

        # ── LR step ───────────────────────────────────────────────────────
        if epoch < stop_epoch:
            scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        # ── checkpoint ────────────────────────────────────────────────────
        if val_metrics["class_acc"] > best_val_acc:
            best_val_acc = val_metrics["class_acc"]
            best_val_epoch = epoch
            ckpt_path = log_dir / f"best_model_{args.seed}.pth"
            torch.save(model.state_dict(), ckpt_path)
            print(f"  ✓ New best model saved (epoch {epoch}, val_acc={best_val_acc:.2f}%)")

        # ── log ───────────────────────────────────────────────────────────
        elapsed = time.time() - t0
        print(
            f"Epoch [{epoch:4d}/{args.epochs}]  "
            f"lr={current_lr:.2e}  "
            f"train_loss={train_metrics['loss']:.4f}  "
            f"train_acc={train_metrics['class_acc']:.2f}%  "
            f"val_loss={val_metrics['loss']:.4f}  "
            f"val_acc={val_metrics['class_acc']:.2f}%  "
            f"val_concept_acc={val_metrics['concept_acc']:.2f}%  "
            f"({elapsed:.1f}s)"
        )

        csv_writer.writerow({
            "epoch": epoch,
            "lr": current_lr,
            "train_loss":       train_metrics["loss"],
            "train_class_acc":  train_metrics["class_acc"],
            "train_concept_acc":train_metrics["concept_acc"],
            "val_loss":         val_metrics["loss"],
            "val_class_acc":    val_metrics["class_acc"],
            "val_concept_acc":  val_metrics["concept_acc"],
            "best_val_epoch":   best_val_epoch,
        })
        csv_file.flush()

        # ── early stopping ────────────────────────────────────────────────
        if epoch >= 100 and val_metrics["class_acc"] < 3.0:
            print("Early stop: val accuracy has been below 3% for ≥100 epochs.")
            break
        if epoch - best_val_epoch >= 100:
            print(f"Early stop: val accuracy has not improved for 100 epochs (best at {best_val_epoch}).")
            break

    csv_file.close()
    print(f"\nTraining complete. Best val acc: {best_val_acc:.2f}% at epoch {best_val_epoch}.")
    print(f"Metrics saved to {csv_path}")
    print(f"Best model saved to {log_dir / f'best_model_{args.seed}.pth'}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Joint CBM (sigmoid bottleneck) on CUB-200-2011")

    # ── paths ─────────────────────────────────────────────────────────────
    p.add_argument("--data_dir",    default="data/class_attr_data_10",
                   help="Directory containing train.pkl / val.pkl / test.pkl")
    p.add_argument("--image_root",  default="data/CUB_200_2011",
                   help="Local CUB_200_2011 directory (contains images/ subfolder)")
    p.add_argument("--log_dir",     default="outputs/joint_sigmoid",
                   help="Where to save checkpoints and metrics")

    # ── model ─────────────────────────────────────────────────────────────
    p.add_argument("--classifier",  default="linear", choices=["linear", "anfis"],
                   help="C→Y classifier: 'linear' (112→200) or 'anfis'")
    p.add_argument("--num_rules",   type=int, default=4,
                   help="Number of ANFIS rules per class (ignored for linear)")
    p.add_argument("--freeze_backbone", action="store_true", default=False,
                   help="Freeze InceptionV3 conv layers; default is end-to-end finetuning")

    # ── optimisation (canonical joint-sigmoid defaults) ───────────────────
    p.add_argument("--lr",               type=float, default=0.001)
    p.add_argument("--weight_decay",     type=float, default=0.0004)
    p.add_argument("--batch_size",  "-b",type=int,   default=64)
    p.add_argument("--epochs",      "-e",type=int,   default=1000)
    p.add_argument("--scheduler_step",   type=int,   default=1000,
                   help="StepLR step size in epochs")
    p.add_argument("--attr_loss_weight", type=float, default=0.01,
                   help="λ: weight on the concept supervision loss")
    p.add_argument("--normalize_loss",   action="store_true", default=True,
                   help="Divide total loss by (1 + λ·K)")
    p.add_argument("--no_normalize_loss", dest="normalize_loss", action="store_false")

    # ── data split ────────────────────────────────────────────────────────
    # Default True = paper mode: train on train+val, evaluate on test (-ckpt 1).
    # Pass --no_trainval to train on train only and evaluate on val (dev mode).
    p.add_argument("--use_trainval",    dest="use_trainval", action="store_true",  default=True)
    p.add_argument("--no_trainval",     dest="use_trainval", action="store_false",
                   help="Dev mode: train on train split, evaluate on val split")

    # ── misc ──────────────────────────────────────────────────────────────
    p.add_argument("--seed",        type=int, default=1)
    p.add_argument("--num_workers", type=int, default=4)

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    # Append seed to log_dir so multiple seeds don't collide
    args.log_dir = str(Path(args.log_dir) / f"seed_{args.seed}")
    train(args)
