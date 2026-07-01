"""
train_sequential.py — Two-stage sequential CBM training.

Replicates the exact settings from the original CBM paper's sequential experiments:

  Stage 1  X → C  (Concept_XtoC):
    python3 src/experiments.py cub Concept_XtoC --seed 1 -ckpt 1 \\
        -e 1000 -optimizer sgd -pretrained -use_aux -use_attr \\
        -weighted_loss multiple -n_attributes 112 -normalize_loss \\
        -b 64 -weight_decay 0.00004 -lr 0.01 -scheduler_step 1000 -bottleneck

  Stage 2  C → Y  (Sequential_CtoY):
    python3 src/experiments.py cub Sequential_CtoY --seed 1 \\
        -e 1000 -optimizer sgd -use_attr -n_attributes 112 -no_img \\
        -b 64 -weight_decay 0.00004 -lr 0.001 -scheduler_step 1000

Stage 1  X → C  (ConceptPredictor)
    Train InceptionV3 to predict 112 binary concept labels using per-concept
    weighted BCE.  Auxiliary branch weighted 0.4 vs 1.0 (main).
    Loss normalised by K=112 (bottleneck mode).
    Default split: train+val → test  (-ckpt 1 in original).
    Early-stopping and checkpointing on concept accuracy.

Stage 2  C → Y  (ConceptClassifier or FirstOrderANFISClassifier)
    Concept source is ALWAYS predicted: run the stage-1 model on images to
    obtain σ(logits), then train C→Y on those soft concept vectors.
    Default split: train → val  (no -ckpt in original Sequential_CtoY).
    Early-stopping on val class accuracy.

Usage:
    # paper defaults — linear C→Y
    python src/train_sequential.py --classifier linear --seed 1

    # ANFIS C→Y
    python src/train_sequential.py --classifier anfis --num_rules 1 --seed 1

    # skip stage 1 if already trained
    python src/train_sequential.py --skip_stage1 \\
        --stage1_ckpt outputs/sequential/seed_1/stage1/best_model_1.pth
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import sys
sys.path.insert(0, str(Path(__file__).parent))

from data import (
    N_CLASSES, N_CONCEPTS, CLASS_CERT_SOURCES, DEFAULT_CLASS_CERT_LABELS_PATH,
    CLASS_CERT_112_SOURCES, DEFAULT_CLASS_CERT_112_LABELS_PATH,
    build_transform, find_class_imbalance, load_data, parse_concept_indices,
    is_native_subset_source, class_cert_subset,
)

# Inference always uses the eval transform regardless of split name.
_EVAL_TRANSFORM = build_transform(is_train=False)
from model import ConceptClassifier, MLPClassifier, ConceptPredictor, FirstOrderANFISClassifier, DCNFISClassifier

# ── constants (match original repo) ──────────────────────────────────────────
MIN_LR        = 1e-4
LR_DECAY_SIZE = 0.1


# ─────────────────────────────────────────────────────────────────────────────
# Shared utilities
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
    col_idx: torch.Tensor | None = None,
) -> dict[str, float]:
    """One epoch for X → C.

    Loss = (Σ_k w_k * BCE_k(main) + 0.4 * Σ_k w_k * BCE_k(aux)) / K
    Matches original -bottleneck -normalize_loss: total_loss = sum(attr_losses) / n_attributes.

    ``col_idx`` (Exp 9): when set, the GT concept targets are sliced to those
    columns so the model is trained against only the subset bottleneck.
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
            if col_idx is not None:
                attr_labels = attr_labels.index_select(1, col_idx)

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
            # Binarize targets for the accuracy metric so soft labels (in (0,1))
            # are scored against their hard interpretation (target >= 0.5).
            acc_m.update(
                binary_accuracy(torch.sigmoid(main_logits), (attr_labels >= 0.5).float()), B)

    return {"loss": loss_m.avg, "concept_acc": acc_m.avg}


def train_stage1(args: argparse.Namespace, device: torch.device,
                 subset: list[int]) -> Path:
    """Train ConceptPredictor (X → C).  Returns path to best checkpoint.

    ``subset`` selects which of the 112 concept columns the predictor learns
    (Exp 9: 22 columns); defaults to all 112 elsewhere.
    """
    log_dir = Path(args.log_dir) / "stage1"
    log_dir.mkdir(parents=True, exist_ok=True)
    num_concepts = len(subset)
    # Native-subset sources (Exp 10 class_cert_*) return the 22-d vector already,
    # so there is NO 112->subset column slicing (col_idx=None); the head width is
    # still len(subset)=22 and imbalance is weighted on the same subset columns.
    native = is_native_subset_source(args.concept_label_source)
    col_idx = None if native else torch.tensor(subset, dtype=torch.long, device=device)

    data_dir   = Path(args.data_dir)
    image_root = Path(args.image_root)

    # -ckpt 1 in original: train on train+val, evaluate on test.
    if args.use_trainval:
        train_pkls = [data_dir / "train.pkl", data_dir / "val.pkl"]
        eval_pkls  = [data_dir / "test.pkl"]
        split_desc = "train+val → test  (paper mode)"
    else:
        train_pkls = [data_dir / "train.pkl"]
        eval_pkls  = [data_dir / "val.pkl"]
        split_desc = "train → val  (dev mode)"

    cls_src = args.concept_label_source
    ccp    = args.class_cert_labels_path
    ccp112 = args.class_cert_112_labels_path
    train_loader      = load_data(train_pkls, image_root, args.batch_size, num_workers=args.num_workers,
                                  concept_label_source=cls_src, class_cert_labels_path=ccp,
                                  class_cert_112_labels_path=ccp112)
    train_eval_loader = load_data(train_pkls, image_root, args.batch_size,
                                  transform=_EVAL_TRANSFORM, num_workers=args.num_workers,
                                  concept_label_source=cls_src, class_cert_labels_path=ccp,
                                  class_cert_112_labels_path=ccp112)
    val_loader        = load_data(eval_pkls,  image_root, args.batch_size,
                                  transform=_EVAL_TRANSFORM, num_workers=args.num_workers,
                                  concept_label_source=cls_src, class_cert_labels_path=ccp,
                                  class_cert_112_labels_path=ccp112)

    imbalance       = find_class_imbalance(data_dir / "train.pkl")
    imbalance       = [imbalance[i] for i in subset]          # restrict to the bottleneck
    concept_weights = build_concept_weights(imbalance, device)

    model = ConceptPredictor(
        num_concepts=num_concepts,
        pretrained=True,
        freeze_backbone=args.freeze_backbone,
    ).to(device)

    optimizer = torch.optim.SGD(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.s1_lr, momentum=0.9, weight_decay=args.s1_weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=args.scheduler_step, gamma=LR_DECAY_SIZE)
    stop_ep   = stop_epoch_for(args.s1_lr, args.scheduler_step)

    csv_path = log_dir / "metrics.csv"
    with open(csv_path, "w", newline="") as f:
        csv.DictWriter(f, ["epoch", "lr",
                           "train_loss", "train_concept_acc",
                           "test_loss",  "test_concept_acc", "best_epoch"]).writeheader()

    ckpt_path     = log_dir / f"best_model_{args.seed}.pth"
    best_test_acc = 0.0
    best_epoch    = -1

    print("\n── Stage 1: X → C ───────────────────────────────────────────")
    print(f"   splits : {split_desc}")
    print(f"   concepts : {num_concepts}/{N_CONCEPTS}"
          f"{'  (subset: ' + str(subset) + ')' if num_concepts != N_CONCEPTS else ''}")
    print(f"   concept labels : {args.concept_label_source}")
    print(f"   backbone : {'FROZEN (head-only linear probe)' if args.freeze_backbone else 'fine-tuned end-to-end'}")
    print(f"   lr={args.s1_lr}  wd={args.s1_weight_decay}  stop_epoch={stop_ep}\n")

    for epoch in range(args.epochs):
        t0 = time.time()

        tr = run_xc_epoch(model, train_loader, optimizer, concept_weights, device, True, col_idx)
        te = run_xc_epoch(model, val_loader,   None,      concept_weights, device, False, col_idx)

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
            csv.DictWriter(f, ["epoch", "lr", "train_loss", "train_concept_acc",
                               "test_loss", "test_concept_acc", "best_epoch"]).writerow({
                "epoch": epoch, "lr": lr_now,
                "train_loss": tr["loss"], "train_concept_acc": tr["concept_acc"],
                "test_loss":  te["loss"], "test_concept_acc":  te["concept_acc"],
                "best_epoch": best_epoch,
            })

        if epoch >= 100 and te["concept_acc"] < 55.0:
            print("Early stop: concept accuracy stuck near chance.")
            break
        if epoch - best_epoch >= 100:
            print("Early stop: concept acc not improved for 100 epochs.")
            break

    print(f"\nStage 1 done.  Best concept acc: {best_test_acc:.2f}% at epoch {best_epoch}")
    return ckpt_path


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — C → Y  (data helpers)
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def _predict_concepts(
    model_path: Path,
    pkl_paths: list[Path],
    image_root: Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    num_concepts: int = N_CONCEPTS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run trained ConceptPredictor on images; return (sigmoid_concepts [N,K], labels [N]).

    The Stage-1 predictor already outputs exactly ``num_concepts`` (Exp 9: 22),
    so its predictions are the bottleneck vector directly — no column slicing here.
    """
    model = ConceptPredictor(num_concepts=num_concepts, pretrained=False).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    loader = load_data(pkl_paths, image_root, batch_size,
                       transform=_EVAL_TRANSFORM, num_workers=num_workers,
                       shuffle=False, drop_last=False)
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
    num_concepts: int = N_CONCEPTS,
) -> tuple[DataLoader, DataLoader]:
    """Build (train_loader, val_loader) for the C → Y stage.

    Sequential: concept source is ALWAYS predicted (σ(stage-1 logits)).
    Split: train → val  (no -ckpt in original Sequential_CtoY).
    """
    data_dir   = Path(args.data_dir)
    image_root = Path(args.image_root)

    # Sequential_CtoY in the original does NOT use -ckpt → train → val split.
    train_pkls = [data_dir / "train.pkl"]
    eval_pkls  = [data_dir / "val.pkl"]
    split_desc = "train → val"

    print(f"  Concept source: predicted (running stage-1 inference…)  ({split_desc})")
    tr_c, tr_y = _predict_concepts(stage1_ckpt, train_pkls,
                                   image_root, args.batch_size,
                                   args.num_workers, device, num_concepts)
    va_c, va_y = _predict_concepts(stage1_ckpt, eval_pkls,
                                   image_root, args.batch_size,
                                   args.num_workers, device, num_concepts)

    train_loader = DataLoader(TensorDataset(tr_c, tr_y), batch_size=args.batch_size,
                              shuffle=True,  drop_last=True,  num_workers=0, pin_memory=True)
    val_loader   = DataLoader(TensorDataset(va_c, va_y), batch_size=args.batch_size,
                              shuffle=False, drop_last=False, num_workers=0, pin_memory=True)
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


def _classifier_tag(args: argparse.Namespace) -> str:
    """Filesystem tag for the Stage-2 classifier (keeps reruns from colliding)."""
    if args.classifier == "linear":
        return f"linear_h{args.hidden_dim}" if args.hidden_dim > 0 else "linear"
    if args.classifier == "dcnfis":
        if getattr(args, "dcnfis_aggregation", "logsumexp") == "weighted_avg":
            return f"dcnfis_r{args.num_rules}_wavg"
        return f"dcnfis_r{args.num_rules}"
    return f"anfis_r{args.num_rules}"


def train_stage2(
    args: argparse.Namespace,
    stage1_ckpt: Path,
    device: torch.device,
    subset: list[int],
) -> Path:
    """Train C → Y on predicted concept vectors.  Returns path to best checkpoint."""
    # Log dir includes classifier type so reruns don't collide.
    classifier_tag = _classifier_tag(args)
    log_dir = Path(args.log_dir) / f"stage2_{classifier_tag}"
    log_dir.mkdir(parents=True, exist_ok=True)
    num_concepts = len(subset)

    train_loader, val_loader = _make_cy_loaders(args, stage1_ckpt, device, num_concepts)

    if args.classifier == "linear":
        if args.hidden_dim > 0:
            model = MLPClassifier(num_concepts, args.hidden_dim, N_CLASSES).to(device)
        else:
            model = ConceptClassifier(num_concepts, N_CLASSES).to(device)
    elif args.classifier == "dcnfis":
        model = DCNFISClassifier(
            num_concepts=num_concepts,
            num_classes=N_CLASSES,
            num_rules=args.num_rules,
            aggregation=getattr(args, "dcnfis_aggregation", "logsumexp"),
        ).to(device)
    else:
        model = FirstOrderANFISClassifier(
            num_concepts=num_concepts,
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
        csv.DictWriter(f, ["epoch", "lr",
                           "train_loss", "train_class_acc",
                           "test_loss",  "test_class_acc", "best_epoch"]).writeheader()

    ckpt_path     = log_dir / f"best_model_{args.seed}.pth"
    best_test_acc = 0.0
    best_epoch    = -1

    print("\n── Stage 2: C → Y (predicted concepts) ─────────────────────")
    print(f"   classifier={args.classifier}  hidden_dim={args.hidden_dim}  num_rules={args.num_rules}")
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
            csv.DictWriter(f, ["epoch", "lr", "train_loss", "train_class_acc",
                               "test_loss", "test_class_acc", "best_epoch"]).writerow({
                "epoch": epoch, "lr": lr_now,
                "train_loss": tr["loss"], "train_class_acc": tr["class_acc"],
                "test_loss":  te["loss"], "test_class_acc":  te["class_acc"],
                "best_epoch": best_epoch,
            })

        if epoch >= 100 and te["class_acc"] < 3.0:
            print("Early stop: class accuracy stuck near chance.")
            break
        if epoch - best_epoch >= 100:
            print("Early stop: class acc not improved for 100 epochs.")
            break

    print(f"\nStage 2 done.  Best class acc: {best_test_acc:.2f}% at epoch {best_epoch}")

    # result.json — describes the trained head so downstream tools (e.g.
    # tti_cy_subset.py) can rebuild it from this dir alone.  Same schema as the
    # Exp-8 heads, with concept_indices recording the bottleneck subset.
    n_params = sum(p.numel() for p in model.parameters())
    if is_native_subset_source(args.concept_label_source):
        experiment = 10
    elif num_concepts != N_CONCEPTS:
        experiment = 9
    else:
        experiment = 1
    result = {
        "experiment": experiment,
        "concept_source": "predicted",
        "concept_label_source": args.concept_label_source,
        "classifier": args.classifier,
        "tag": classifier_tag,
        "num_rules": args.num_rules if args.classifier != "linear" else None,
        "hidden_dim": args.hidden_dim if args.classifier == "linear" else None,
        "dcnfis_aggregation": (getattr(args, "dcnfis_aggregation", "logsumexp")
                               if args.classifier == "dcnfis" else None),
        "n_concepts": num_concepts,
        "concept_indices": list(subset),
        "n_params": n_params,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_val_acc": round(best_test_acc, 4),
        "test_acc": None,                # test number comes from eval_sequential.py
        "ckpt": str(ckpt_path),
    }
    with open(log_dir / "result.json", "w") as f:
        json.dump(result, f, indent=2)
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

    # Concept bottleneck subset.  Exp 9: --concept_indices selects 22 of the 112
    # columns (sliced at every stage).  Exp 10: a native class_cert_* source is
    # already the 22-d subset, so --concept_indices is dropped and the subset is
    # read from the label file (SUBSET_112) for imbalance + recorded metadata.
    if is_native_subset_source(args.concept_label_source):
        if args.concept_indices.strip():
            raise SystemExit(
                "--concept_indices must NOT be set with a class_cert_* source "
                "(the source is already the 22-d subset).")
        subset = class_cert_subset(args.class_cert_labels_path)
    else:
        subset = parse_concept_indices(args.concept_indices)

    # ── Stage 1 ───────────────────────────────────────────────────────────
    if args.skip_stage1:
        assert args.stage1_ckpt, "--stage1_ckpt required when --skip_stage1 is set"
        stage1_ckpt = Path(args.stage1_ckpt)
        print(f"Skipping stage 1 — using checkpoint: {stage1_ckpt}")
    else:
        stage1_ckpt = train_stage1(args, device, subset)

    # ── Stage 2 ───────────────────────────────────────────────────────────
    train_stage2(args, stage1_ckpt, device, subset)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Sequential two-stage CBM training on CUB-200-2011")

    # ── paths ─────────────────────────────────────────────────────────────
    p.add_argument("--data_dir",    default="data/class_attr_data_10")
    p.add_argument("--image_root",  default="data/CUB_200_2011")
    p.add_argument("--log_dir",     default="outputs/sequential")

    # ── stage 1 ───────────────────────────────────────────────────────────
    p.add_argument("--skip_stage1",  action="store_true",
                   help="Skip stage-1 training and load an existing checkpoint")
    p.add_argument("--stage1_ckpt",  default="",
                   help="Path to pre-trained ConceptPredictor state_dict "
                        "(required when --skip_stage1 is set)")
    # Paper Concept_XtoC: lr=0.01, wd=0.00004
    p.add_argument("--s1_lr",           type=float, default=0.01)
    p.add_argument("--s1_weight_decay", type=float, default=0.00004)
    # Exp 5: train the concept predictor on instance-level concept targets.
    # Exp 10: class_cert_* sources are native 22-d (soft certainty / hard / shuffled).
    p.add_argument("--concept_label_source", default="class",
                   choices=["class", "instance_hard", "instance_soft",
                            "class_cert_soft", "class_cert_hard", "class_cert_shuffled",
                            "class_cert_soft_112", "class_cert_hard_112", "class_cert_shuffled_112"],
                   help="Stage-1 concept targets: class-level (default), per-image "
                        "instance labels (Exp 5), native 22-d certainty-modulated "
                        "concepts (Exp 10 class_cert_*; no --concept_indices), or "
                        "full 112-d certainty-modulated concepts (Exp 11 class_cert_*_112).")
    p.add_argument("--class_cert_labels_path", default=DEFAULT_CLASS_CERT_LABELS_PATH,
                   help="Path to the class_cert label table (Exp 10), built by "
                        "src/build_class_cert_labels.py.")
    p.add_argument("--class_cert_112_labels_path", default=DEFAULT_CLASS_CERT_112_LABELS_PATH,
                   help="Path to the 112-d class_cert label table (Exp 11), built by "
                        "src/build_class_cert_labels_112.py.")
    # Exp 6: freeze the InceptionV3 backbone and train only the concept head(s).
    p.add_argument("--freeze_backbone", action="store_true",
                   help="Freeze the InceptionV3 backbone in stage 1 and train "
                        "only the concept head(s) — a linear probe on frozen "
                        "ImageNet features (Exp 6).")
    # Exp 9: restrict the concept bottleneck to a subset of the 112 columns.
    p.add_argument("--concept_indices", default="",
                   help="Comma-separated 0-indexed columns into the 112-vector to "
                        "use as the bottleneck (Exp 9: the 22 interpretable cols). "
                        "Stage 1 outputs only these concepts and Stage 2 consumes "
                        "them. Empty = all 112 (default).")

    # ── stage 2 ───────────────────────────────────────────────────────────
    # Concept source is always "predicted" for sequential — not a user option.
    p.add_argument("--classifier",  default="linear", choices=["linear", "anfis", "dcnfis"])
    p.add_argument("--num_rules",   type=int, default=1,
                   help="ANFIS/DCNFIS rules per class (ignored for linear)")
    p.add_argument("--dcnfis_aggregation", default="logsumexp",
                   choices=["logsumexp", "weighted_avg"],
                   help="DCNFIS rule aggregation within a class (ignored otherwise)")
    p.add_argument("--hidden_dim",  type=int, default=0,
                   help="Hidden layer size for large linear MLP (0 = plain linear, e.g. 512 for large)")
    # Paper Sequential_CtoY: lr=0.001, wd=0.00004
    p.add_argument("--s2_lr",           type=float, default=0.001)
    p.add_argument("--s2_weight_decay", type=float, default=0.00004)

    # ── shared ────────────────────────────────────────────────────────────
    # Stage 1 uses train+val → test by default (-ckpt 1 in original Concept_XtoC).
    # Stage 2 always uses train → val (original Sequential_CtoY has no -ckpt).
    p.add_argument("--use_trainval",  dest="use_trainval", action="store_true",  default=True,
                   help="Stage-1 trains on train+val, evaluates on test (paper mode)")
    p.add_argument("--no_trainval",   dest="use_trainval", action="store_false",
                   help="Stage-1 dev mode: train on train split, evaluate on val split")
    p.add_argument("--epochs",        "-e", type=int, default=1000)
    p.add_argument("--batch_size",    "-b", type=int, default=64)
    p.add_argument("--scheduler_step",      type=int, default=1000)
    p.add_argument("--num_workers",         type=int, default=4)
    p.add_argument("--seed",                type=int, default=1)

    args = p.parse_args()
    # Embed seed and classifier in log_dir so reruns never collide.
    args.log_dir = str(Path(args.log_dir) / f"seed_{args.seed}_{_classifier_tag(args)}")
    return args


if __name__ == "__main__":
    main(parse_args())
