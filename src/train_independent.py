"""
train_independent.py — Two-stage independent CBM training.

Stage 1  X → C  (ConceptPredictor)
    Train InceptionV3 to predict 112 binary concept labels using weighted BCE.
    Auxiliary branch weighted 0.4 vs 1.0 (main).  Loss normalised by K=112.
    Early-stopping and checkpointing on val concept accuracy.

Stage 2  C → Y  (ConceptClassifier or FirstOrderANFISClassifier)
    Train a concept-to-class model on concept vectors + class labels.
    --concept_source gt        : use ground-truth binary labels from pkl  (independent)
    --concept_source predicted : run stage-1 model on images, use σ(logits) (sequential)
    Early-stopping on val class accuracy.

Usage:
    # independent model, linear C→Y
    python src/train_independent.py --classifier linear --seed 1

    # independent model, ANFIS C→Y (1 rule per class)
    python src/train_independent.py --classifier anfis --num_rules 1 --seed 1

    # skip stage 1 if already trained
    python src/train_independent.py --classifier anfis --skip_stage1 \\
        --stage1_ckpt outputs/independent/seed_1/stage1/best_model_1.pth
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset

import sys
sys.path.insert(0, str(Path(__file__).parent))

from data import (
    N_CLASSES, N_CONCEPTS,
    CUBDataset, build_transform,
    find_class_imbalance, load_data,
)
from model import ConceptClassifier, ConceptPredictor, FirstOrderANFISClassifier

# ── constants ─────────────────────────────────────────────────────────────────
MIN_LR        = 1e-4
LR_DECAY_SIZE = 0.1

# Inference always uses the eval transform regardless of split name.
_EVAL_TRANSFORM = build_transform(is_train=False)


# ─────────────────────────────────────────────────────────────────────────────
# Shared utilities  (mirrors train.py)
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class AverageMeter:
    def __init__(self):   self.reset()
    def reset(self):      self.sum = 0.0; self.count = 0
    def update(self, v, n=1): self.sum += v * n; self.count += n
    @property
    def avg(self): return self.sum / self.count if self.count else 0.0


def top1_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return (logits.argmax(1) == labels).float().mean().item() * 100.0


def binary_accuracy(probs: torch.Tensor, labels: torch.Tensor) -> float:
    return ((probs >= 0.5).float() == labels).float().mean().item() * 100.0


def build_concept_weights(imbalance: list[float], device: torch.device) -> torch.Tensor:
    return torch.tensor(imbalance, dtype=torch.float32, device=device)


def concept_bce(logits: torch.Tensor, labels: torch.Tensor,
                weights: torch.Tensor) -> torch.Tensor:
    """Vectorised weighted BCE: Σ_k w_k * mean_batch(BCE_k).  Returns scalar."""
    raw = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    return (raw * weights).mean(dim=0).sum()


def stop_epoch_for(lr: float, scheduler_step: int) -> int:
    return int(math.log(MIN_LR / lr) / math.log(LR_DECAY_SIZE)) * scheduler_step


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — X → C
# ─────────────────────────────────────────────────────────────────────────────

def run_xc_epoch(
    model: ConceptPredictor,
    loader: DataLoader,
    optimizer,
    concept_weights: torch.Tensor,
    device: torch.device,
    is_training: bool,
) -> dict[str, float]:
    """One epoch for X → C.

    Loss = (Σ_k w_k * BCE_k(main) + 0.4 * Σ_k w_k * BCE_k(aux)) / K
    Metric: binary concept accuracy on main predictions.
    """
    model.train() if is_training else model.eval()
    K = concept_weights.shape[0]
    loss_m = AverageMeter()
    acc_m  = AverageMeter()

    ctx = torch.enable_grad() if is_training else torch.no_grad()
    with ctx:
        for images, _class_labels, attr_labels in loader:
            images      = images.to(device, non_blocking=True)
            attr_labels = attr_labels.to(device, non_blocking=True)

            if is_training:
                main_logits, aux_logits = model(images)
                loss = (concept_bce(main_logits, attr_labels, concept_weights)
                        + 0.4 * concept_bce(aux_logits, attr_labels, concept_weights)) / K
            else:
                main_logits = model(images)
                loss = concept_bce(main_logits, attr_labels, concept_weights) / K

            if is_training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            B = images.size(0)
            loss_m.update(loss.item(), B)
            acc_m.update(binary_accuracy(torch.sigmoid(main_logits), attr_labels), B)

    return {"loss": loss_m.avg, "concept_acc": acc_m.avg}


def train_stage1(args: argparse.Namespace, device: torch.device) -> Path:
    """Train ConceptPredictor (X → C).  Returns path to best checkpoint."""
    log_dir = Path(args.log_dir) / "stage1"
    log_dir.mkdir(parents=True, exist_ok=True)

    data_dir   = Path(args.data_dir)
    image_root = Path(args.image_root)

    if args.use_trainval:
        train_pkls = [data_dir / "train.pkl", data_dir / "val.pkl"]
        eval_pkls  = [data_dir / "test.pkl"]
        split_desc = "train+val → test"
    else:
        train_pkls = [data_dir / "train.pkl"]
        eval_pkls  = [data_dir / "val.pkl"]
        split_desc = "train → val"

    train_loader = load_data(train_pkls, image_root, args.batch_size, num_workers=args.num_workers)
    val_loader   = load_data(eval_pkls,  image_root, args.batch_size, num_workers=args.num_workers)

    imbalance       = find_class_imbalance(data_dir / "train.pkl")
    concept_weights = build_concept_weights(imbalance, device)

    model = ConceptPredictor(
        num_concepts=N_CONCEPTS,
        pretrained=True,
        freeze_backbone=False,
    ).to(device)

    optimizer = torch.optim.SGD(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.s1_lr, momentum=0.9, weight_decay=args.s1_weight_decay,
    )
    scheduler  = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=args.scheduler_step, gamma=LR_DECAY_SIZE)
    stop_ep    = stop_epoch_for(args.s1_lr, args.scheduler_step)

    csv_path = log_dir / "metrics.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, ["epoch","lr",
                               "train_loss","train_concept_acc",
                               "test_loss","test_concept_acc","best_epoch"])
        w.writeheader()

    ckpt_path      = log_dir / f"best_model_{args.seed}.pth"
    best_test_acc  = 0.0
    best_epoch     = -1

    print("\n── Stage 1: X → C ───────────────────────────────────────────")
    print(f"   splits: {split_desc}")
    print(f"   lr={args.s1_lr}  wd={args.s1_weight_decay}  stop_epoch={stop_ep}\n")

    for epoch in range(args.epochs):
        t0 = time.time()

        tr = run_xc_epoch(model, train_loader, optimizer, concept_weights, device, True)
        te = run_xc_epoch(model, val_loader,   None,      concept_weights, device, False)

        if epoch < stop_ep:
            scheduler.step()
        lr_now = optimizer.param_groups[0]["lr"]

        if te["concept_acc"] > best_test_acc:
            best_test_acc = te["concept_acc"]
            best_epoch    = epoch
            torch.save(model.state_dict(), ckpt_path)
            print(f"  ✓ epoch {epoch:4d}  test_concept_acc={best_test_acc:.2f}%  (saved)")

        print(f"  Epoch [{epoch:4d}]  lr={lr_now:.2e}  "
              f"train_loss={tr['loss']:.4f}  train_c_acc={tr['concept_acc']:.2f}%  "
              f"test_loss={te['loss']:.4f}  test_c_acc={te['concept_acc']:.2f}%  "
              f"({time.time()-t0:.1f}s)")

        with open(csv_path, "a", newline="") as f:
            csv.DictWriter(f, ["epoch","lr","train_loss","train_concept_acc",
                               "test_loss","test_concept_acc","best_epoch"]).writerow({
                "epoch": epoch, "lr": lr_now,
                "train_loss": tr["loss"], "train_concept_acc": tr["concept_acc"],
                "test_loss":  te["loss"], "test_concept_acc":  te["concept_acc"],
                "best_epoch": best_epoch,
            })

        if epoch >= 100 and te["concept_acc"] < 55.0:  # random-chance concept acc ~50%
            print("Early stop: concept accuracy stuck near chance.")
            break
        if epoch - best_epoch >= 100:
            print(f"Early stop: concept acc not improved for 100 epochs.")
            break

    print(f"\nStage 1 done.  Best test concept acc: {best_test_acc:.2f}% at epoch {best_epoch}")
    return ckpt_path


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — C → Y  (data helpers)
# ─────────────────────────────────────────────────────────────────────────────

def _load_gt_concepts(pkl_paths: list[Path]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (concepts [N,112], labels [N]) from pkl files using ground-truth attrs."""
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
def _predict_concepts(
    model_path: Path,
    pkl_paths: list[Path],
    image_root: Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run trained ConceptPredictor on images; return (sigmoid_concepts, labels)."""
    model = ConceptPredictor(num_concepts=N_CONCEPTS, pretrained=False).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    loader = load_data(pkl_paths, image_root, batch_size,
                       transform=_EVAL_TRANSFORM, num_workers=num_workers)
    all_concepts, all_labels = [], []
    for images, class_labels, _ in loader:
        logits = model(images.to(device))
        all_concepts.append(torch.sigmoid(logits).cpu())
        all_labels.append(class_labels)

    return torch.cat(all_concepts), torch.cat(all_labels)


def _make_cy_loaders(
    args: argparse.Namespace,
    stage1_ckpt: Path,
    device: torch.device,
) -> tuple[DataLoader, DataLoader]:
    """Build (train_loader, val_loader) for the C → Y stage."""
    data_dir   = Path(args.data_dir)
    image_root = Path(args.image_root)

    if args.use_trainval:
        train_pkls = [data_dir / "train.pkl", data_dir / "val.pkl"]
        eval_pkls  = [data_dir / "test.pkl"]
        split_desc = "train+val → test"
    else:
        train_pkls = [data_dir / "train.pkl"]
        eval_pkls  = [data_dir / "val.pkl"]
        split_desc = "train → val"

    if args.concept_source == "gt":
        print(f"  Concept source: ground-truth labels  ({split_desc})")
        tr_c, tr_y = _load_gt_concepts(train_pkls)
        va_c, va_y = _load_gt_concepts(eval_pkls)
    else:
        print(f"  Concept source: predicted (running stage-1 inference…)  ({split_desc})")
        tr_c, tr_y = _predict_concepts(stage1_ckpt, train_pkls,
                                       image_root, args.batch_size,
                                       args.num_workers, device)
        va_c, va_y = _predict_concepts(stage1_ckpt, eval_pkls,
                                       image_root, args.batch_size,
                                       args.num_workers, device)

    train_ds = TensorDataset(tr_c, tr_y)
    val_ds   = TensorDataset(va_c, va_y)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  drop_last=True,
                              num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, drop_last=False,
                              num_workers=0, pin_memory=True)
    return train_loader, val_loader


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — C → Y  (training loop)
# ─────────────────────────────────────────────────────────────────────────────

def run_cy_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
    is_training: bool,
) -> dict[str, float]:
    model.train() if is_training else model.eval()
    loss_m = AverageMeter()
    acc_m  = AverageMeter()

    ctx = torch.enable_grad() if is_training else torch.no_grad()
    with ctx:
        for concepts, class_labels in loader:
            concepts     = concepts.to(device, non_blocking=True)
            class_labels = class_labels.to(device, non_blocking=True)

            logits = model(concepts)
            loss   = criterion(logits, class_labels)

            if is_training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            B = concepts.size(0)
            loss_m.update(loss.item(), B)
            acc_m.update(top1_accuracy(logits, class_labels), B)

    return {"loss": loss_m.avg, "class_acc": acc_m.avg}


def train_stage2(
    args: argparse.Namespace,
    stage1_ckpt: Path,
    device: torch.device,
) -> Path:
    """Train C → Y model.  Returns path to best checkpoint."""
    log_dir = Path(args.log_dir) / "stage2"
    log_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = _make_cy_loaders(args, stage1_ckpt, device)

    if args.classifier == "linear":
        model = ConceptClassifier(N_CONCEPTS, N_CLASSES).to(device)
    else:
        model = FirstOrderANFISClassifier(
            num_concepts=N_CONCEPTS,
            num_classes=N_CLASSES,
            num_rules=args.num_rules,
        ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.s2_lr, momentum=0.9, weight_decay=args.s2_weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=args.scheduler_step, gamma=LR_DECAY_SIZE)
    stop_ep   = stop_epoch_for(args.s2_lr, args.scheduler_step)

    csv_path = log_dir / "metrics.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, ["epoch","lr",
                               "train_loss","train_class_acc",
                               "test_loss","test_class_acc","best_epoch"])
        w.writeheader()

    ckpt_path     = log_dir / f"best_model_{args.seed}.pth"
    best_test_acc = 0.0
    best_epoch    = -1

    split_desc = "train+val → test" if args.use_trainval else "train → val"
    print("\n── Stage 2: C → Y ───────────────────────────────────────────")
    print(f"   classifier={args.classifier}  num_rules={args.num_rules}  "
          f"concept_source={args.concept_source}")
    print(f"   splits: {split_desc}")
    print(f"   lr={args.s2_lr}  wd={args.s2_weight_decay}  stop_epoch={stop_ep}\n")

    for epoch in range(args.epochs):
        t0 = time.time()

        tr = run_cy_epoch(model, train_loader, optimizer, criterion, device, True)
        te = run_cy_epoch(model, val_loader,   None,      criterion, device, False)

        if epoch < stop_ep:
            scheduler.step()
        lr_now = optimizer.param_groups[0]["lr"]

        if te["class_acc"] > best_test_acc:
            best_test_acc = te["class_acc"]
            best_epoch    = epoch
            torch.save(model.state_dict(), ckpt_path)
            print(f"  ✓ epoch {epoch:4d}  test_class_acc={best_test_acc:.2f}%  (saved)")

        print(f"  Epoch [{epoch:4d}]  lr={lr_now:.2e}  "
              f"train_loss={tr['loss']:.4f}  train_acc={tr['class_acc']:.2f}%  "
              f"test_loss={te['loss']:.4f}  test_acc={te['class_acc']:.2f}%  "
              f"({time.time()-t0:.1f}s)")

        with open(csv_path, "a", newline="") as f:
            csv.DictWriter(f, ["epoch","lr","train_loss","train_class_acc",
                               "test_loss","test_class_acc","best_epoch"]).writerow({
                "epoch": epoch, "lr": lr_now,
                "train_loss": tr["loss"], "train_class_acc": tr["class_acc"],
                "test_loss":  te["loss"], "test_class_acc":  te["class_acc"],
                "best_epoch": best_epoch,
            })

        if epoch >= 100 and te["class_acc"] < 3.0:
            print("Early stop: class accuracy stuck near chance.")
            break
        if epoch - best_epoch >= 100:
            print(f"Early stop: class acc not improved for 100 epochs.")
            break

    print(f"\nStage 2 done.  Best test class acc: {best_test_acc:.2f}% at epoch {best_epoch}")
    return ckpt_path


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / "args.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    # ── Stage 1 ───────────────────────────────────────────────────────────
    if args.skip_stage1:
        assert args.stage1_ckpt, "--stage1_ckpt required when --skip_stage1 is set"
        stage1_ckpt = Path(args.stage1_ckpt)
        print(f"Skipping stage 1 — using checkpoint: {stage1_ckpt}")
    else:
        stage1_ckpt = train_stage1(args, device)

    # ── Stage 2 ───────────────────────────────────────────────────────────
    train_stage2(args, stage1_ckpt, device)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Independent two-stage CBM training on CUB-200-2011")

    # ── paths ─────────────────────────────────────────────────────────────
    p.add_argument("--data_dir",    default="data/class_attr_data_10")
    p.add_argument("--image_root",  default="data/CUB_200_2011")
    p.add_argument("--log_dir",     default="outputs/independent")

    # ── stage 1 ───────────────────────────────────────────────────────────
    p.add_argument("--skip_stage1",  action="store_true",
                   help="Skip stage-1 training and load an existing checkpoint")
    p.add_argument("--stage1_ckpt",  default="",
                   help="Path to a pre-trained ConceptPredictor state_dict "
                        "(required when --skip_stage1 is set)")
    p.add_argument("--s1_lr",            type=float, default=0.01,
                   help="Stage-1 learning rate (original paper: 0.01)")
    p.add_argument("--s1_weight_decay",  type=float, default=0.00004)

    # ── stage 2 ───────────────────────────────────────────────────────────
    p.add_argument("--classifier",    default="anfis", choices=["linear", "anfis"])
    p.add_argument("--num_rules",     type=int, default=1,
                   help="ANFIS rules per class (ignored for linear)")
    p.add_argument("--concept_source", default="gt", choices=["gt", "predicted"],
                   help="gt = ground-truth concept labels (independent model); "
                        "predicted = sigmoid(stage-1 logits) (sequential model)")
    p.add_argument("--s2_lr",            type=float, default=0.001)
    p.add_argument("--s2_weight_decay",  type=float, default=0.00005)

    # ── shared ────────────────────────────────────────────────────────────
    p.add_argument("--use_trainval", action="store_true",
                   help="Train on train+val and evaluate on test (retrain mode). "
                        "Default: train on train only, evaluate on val (matches paper Table 1).")
    p.add_argument("--epochs",        "-e", type=int, default=1000)
    p.add_argument("--batch_size",    "-b", type=int, default=64)
    p.add_argument("--scheduler_step",      type=int, default=1000)
    p.add_argument("--num_workers",         type=int, default=4)
    p.add_argument("--seed",                type=int, default=1)

    args = p.parse_args()
    args.log_dir = str(Path(args.log_dir) / f"seed_{args.seed}")
    return args


if __name__ == "__main__":
    main(parse_args())


python src/eval_noise_robustness.py \
    --linear_ckpt  outputs/independent/seed_1/stage2_linear/best_model_1.pth \
    --out_dir     outputs/noise_robustness_linear