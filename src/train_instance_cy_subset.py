"""
train_instance_cy_subset.py — Experiment 8.

Identical to Experiment 7 (train a single C → Y head directly on the GROUND-TRUTH
instance concept vectors from data/instance_concepts/instance_labels.pt, with NO
Stage-1 backbone) — but the 112-dim instance concept vector is FIRST RESTRICTED to
a small set of human-interpretable attribute groups before it reaches the head.

Where Exp 7 asks "given ALL 112 perfect instance concepts, how separable are the
200 classes?", Exp 8 asks "given only these 7 attribute groups (22 concepts), how
far can each head still separate the classes?".  It is the same concept-ceiling
probe on a deliberately impoverished, interpretable concept bottleneck.

Selected attribute groups (0-indexed columns into the 112-vector) — see
CONCEPT_GROUPS below:

    has_bill_shape    0, 1, 2, 3
    has_head_pattern  37, 38
    has_breast_color  39, 40, 41, 42, 43, 44
    has_bill_length   51, 52
    has_wing_shape    76, 77
    has_tail_pattern  86, 87, 88
    has_bill_color    99, 100, 101
                      -> 22 concepts total (SELECTED_CONCEPTS)

Three heads, each regime:
    linear   MLPClassifier      (22 -> hidden -> 200), plain 22 -> 200 if hidden=0
    anfis    FirstOrderANFIS    (k rules per class)
    dcnfis   DCNFIS             (k rules per class)

Two regimes live side by side in instance_labels.pt:
    hard   binary present/visible      values in {0, 1}
    soft   certainty-graded presence   values in {0, 0.65, 0.85, 0.95}

Protocol (mirrors Exp 7 / the repo's Stage-2 conventions):
    SGD(lr=1e-3, momentum=0.9, wd=4e-5), StepLR(step=1000, gamma=0.1).
    Train on the `train` split, checkpoint the best `val` accuracy, then report
    `test` accuracy with that best checkpoint.  Early-stop if val accuracy does
    not improve for 100 epochs.

Usage:
    python src/train_instance_cy_subset.py --regime hard --classifier dcnfis --num_rules 4
    # restrict to a custom column set instead of the 7 default groups:
    python src/train_instance_cy_subset.py --regime hard --classifier linear \
        --concept_indices 0,1,2,3,99,100,101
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
from torch.utils.data import DataLoader, TensorDataset

# model.py lives alongside this script in src/.
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import ConceptClassifier, MLPClassifier, FirstOrderANFISClassifier, DCNFISClassifier  # noqa: E402

N_CONCEPTS_FULL = 112
N_CLASSES = 200
MIN_LR = 1e-4
LR_DECAY_SIZE = 0.1

# ─────────────────────────────────────────────────────────────────────────────
# Experiment 8 concept subset — the 7 interpretable attribute groups, given as
# 0-indexed column positions into the 112-d instance concept vector.  Verified
# against data/instance_concepts/selected_attr_ids.json names.
# ─────────────────────────────────────────────────────────────────────────────
CONCEPT_GROUPS: dict[str, list[int]] = {
    "has_bill_shape":   [0, 1, 2, 3],
    "has_head_pattern": [37, 38],
    "has_breast_color": [39, 40, 41, 42, 43, 44],
    "has_bill_length":  [51, 52],
    "has_wing_shape":   [76, 77],
    "has_tail_pattern": [86, 87, 88],
    "has_bill_color":   [99, 100, 101],
}
SELECTED_CONCEPTS: list[int] = sorted(i for idxs in CONCEPT_GROUPS.values() for i in idxs)


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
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


def stop_epoch_for(lr: float, scheduler_step: int) -> int:
    return int(math.log(MIN_LR / lr) / math.log(LR_DECAY_SIZE)) * scheduler_step


def parse_concept_indices(raw: str | None) -> list[int]:
    """Resolve the concept-subset columns: the 7 default groups, or a custom list."""
    if raw is None or raw.strip() == "":
        return list(SELECTED_CONCEPTS)
    cols = sorted({int(tok) for tok in raw.split(",") if tok.strip() != ""})
    if not cols:
        raise ValueError("--concept_indices was given but parsed to an empty set")
    bad = [c for c in cols if not (0 <= c < N_CONCEPTS_FULL)]
    if bad:
        raise ValueError(f"concept indices out of range [0,{N_CONCEPTS_FULL}): {bad}")
    return cols


# ─────────────────────────────────────────────────────────────────────────────
# Data — GT instance concepts straight from instance_labels.pt, sliced to subset
# ─────────────────────────────────────────────────────────────────────────────

def load_instance_split(
    pkl_path: Path,
    regime: str,
    instance_labels_path: Path,
    subset: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (concepts [N, len(subset)], labels [N]) for one split.

    Concepts come from instance_labels.pt[regime] keyed by image id and are then
    restricted to the `subset` columns; class labels come from the pkl (same
    order as the pkl records).
    """
    blob = torch.load(instance_labels_path)
    if regime not in blob:
        raise KeyError(f"{instance_labels_path} has no '{regime}' table "
                       f"(found {[k for k in blob if k != 'selected_attr_ids']})")
    table = {int(k): v for k, v in blob[regime].items()}
    col_idx = torch.as_tensor(subset, dtype=torch.long)

    with open(pkl_path, "rb") as f:
        records = pickle.load(f)

    concepts, labels = [], []
    for rec in records:
        rid = int(rec["id"])
        if rid not in table:
            raise KeyError(f"image id {rid} missing from {instance_labels_path}")
        full = torch.as_tensor(table[rid], dtype=torch.float32)  # [112]
        concepts.append(full.index_select(0, col_idx))           # [len(subset)]
        labels.append(int(rec["class_label"]))

    return torch.stack(concepts), torch.tensor(labels, dtype=torch.long)


# ─────────────────────────────────────────────────────────────────────────────
# Model factory
# ─────────────────────────────────────────────────────────────────────────────

def build_model(args: argparse.Namespace, num_concepts: int) -> nn.Module:
    if args.classifier == "linear":
        if args.hidden_dim > 0:
            return MLPClassifier(num_concepts, args.hidden_dim, N_CLASSES)
        return ConceptClassifier(num_concepts, N_CLASSES)
    if args.classifier == "anfis":
        return FirstOrderANFISClassifier(num_concepts, N_CLASSES, num_rules=args.num_rules)
    if args.classifier == "dcnfis":
        return DCNFISClassifier(num_concepts, N_CLASSES, num_rules=args.num_rules)
    raise ValueError(f"unknown classifier {args.classifier!r}")


def classifier_tag(args: argparse.Namespace) -> str:
    if args.classifier == "linear":
        return f"linear_h{args.hidden_dim}" if args.hidden_dim > 0 else "linear"
    return f"{args.classifier}_r{args.num_rules}"


# ─────────────────────────────────────────────────────────────────────────────
# Train / eval loops
# ─────────────────────────────────────────────────────────────────────────────

def run_epoch(model, loader, optimizer, criterion, device, is_training) -> dict[str, float]:
    model.train() if is_training else model.eval()
    loss_m, acc_m = AverageMeter(), AverageMeter()
    ctx = torch.enable_grad() if is_training else torch.no_grad()
    with ctx:
        for concepts, labels in loader:
            concepts = concepts.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(concepts)
            loss = criterion(logits, labels)
            if is_training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            B = concepts.size(0)
            loss_m.update(loss.item(), B)
            acc_m.update(top1_accuracy(logits, labels), B)
    return {"loss": loss_m.avg, "acc": acc_m.avg}


def main(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    subset = parse_concept_indices(args.concept_indices)
    num_concepts = len(subset)

    tag = classifier_tag(args)
    out_dir = Path(args.out_dir) / args.regime / f"seed_{args.seed}_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path(args.data_dir)
    inst_path = Path(args.instance_labels_path)

    tr_c, tr_y = load_instance_split(data_dir / "train.pkl", args.regime, inst_path, subset)
    va_c, va_y = load_instance_split(data_dir / "val.pkl",   args.regime, inst_path, subset)
    te_c, te_y = load_instance_split(data_dir / "test.pkl",  args.regime, inst_path, subset)

    train_loader = DataLoader(TensorDataset(tr_c, tr_y), batch_size=args.batch_size,
                              shuffle=True, drop_last=True)
    val_loader   = DataLoader(TensorDataset(va_c, va_y), batch_size=args.batch_size,
                              shuffle=False, drop_last=False)
    test_loader  = DataLoader(TensorDataset(te_c, te_y), batch_size=args.batch_size,
                              shuffle=False, drop_last=False)

    model = build_model(args, num_concepts).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr,
                                momentum=0.9, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.scheduler_step,
                                                gamma=LR_DECAY_SIZE)
    stop_ep = stop_epoch_for(args.lr, args.scheduler_step)

    print(f"\n=== Exp 8 | regime={args.regime} | {tag} | {n_params:,} params ===")
    print(f"   concept subset: {num_concepts}/{N_CONCEPTS_FULL} cols from "
          f"{len(CONCEPT_GROUPS)} groups -> {subset}")
    print(f"   train={len(tr_y)}  val={len(va_y)}  test={len(te_y)}  device={device}")
    print(f"   lr={args.lr}  wd={args.weight_decay}  stop_epoch={stop_ep}\n")

    csv_path = out_dir / "metrics.csv"
    fields = ["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "best_epoch"]
    with open(csv_path, "w", newline="") as f:
        csv.DictWriter(f, fields).writeheader()

    ckpt_path = out_dir / f"best_model_{args.seed}.pth"
    best_val_acc, best_epoch = 0.0, -1

    for epoch in range(args.epochs):
        t0 = time.time()
        tr = run_epoch(model, train_loader, optimizer, criterion, device, True)
        va = run_epoch(model, val_loader,   None,      criterion, device, False)

        if epoch < stop_ep:
            scheduler.step()
        lr_now = optimizer.param_groups[0]["lr"]

        if va["acc"] > best_val_acc:
            best_val_acc, best_epoch = va["acc"], epoch
            torch.save(model.state_dict(), ckpt_path)
            marker = "  (saved)"
        else:
            marker = ""

        print(f"  Epoch [{epoch:4d}]  lr={lr_now:.2e}  "
              f"train_loss={tr['loss']:.4f} train_acc={tr['acc']:.2f}%  "
              f"val_loss={va['loss']:.4f} val_acc={va['acc']:.2f}%  "
              f"({time.time()-t0:.1f}s){marker}")

        with open(csv_path, "a", newline="") as f:
            csv.DictWriter(f, fields).writerow({
                "epoch": epoch, "lr": lr_now,
                "train_loss": tr["loss"], "train_acc": tr["acc"],
                "val_loss": va["loss"], "val_acc": va["acc"], "best_epoch": best_epoch,
            })

        if epoch - best_epoch >= 100:
            print("Early stop: val acc not improved for 100 epochs.")
            break

    # ── Final test accuracy with the best (val-selected) checkpoint ──────────
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    te = run_epoch(model, test_loader, None, criterion, device, False)
    print(f"\nBest val acc={best_val_acc:.2f}% @ epoch {best_epoch}  |  "
          f"TEST acc={te['acc']:.2f}%")

    result = {
        "experiment": 8,
        "regime": args.regime,
        "classifier": args.classifier,
        "tag": tag,
        "num_rules": args.num_rules if args.classifier != "linear" else None,
        "hidden_dim": args.hidden_dim if args.classifier == "linear" else None,
        "n_concepts": num_concepts,
        "concept_indices": subset,
        "concept_groups": list(CONCEPT_GROUPS.keys()),
        "n_params": n_params,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val_acc, 4),
        "test_acc": round(te["acc"], 4),
        "ckpt": str(ckpt_path),
    }
    with open(out_dir / "result.json", "w") as f:
        json.dump(result, f, indent=2)
    with open(out_dir / "args.json", "w") as f:
        json.dump(vars(args), f, indent=2)
    print(f"Saved {out_dir / 'result.json'}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Exp 8: C→Y heads on a subset of GT instance concepts")
    p.add_argument("--regime", required=True, choices=["hard", "soft"])
    p.add_argument("--classifier", required=True, choices=["linear", "anfis", "dcnfis"])
    p.add_argument("--num_rules", type=int, default=4,
                   help="ANFIS/DCNFIS rules per class (ignored for linear)")
    p.add_argument("--hidden_dim", type=int, default=512,
                   help="Linear MLP hidden size (0 = plain linear num_concepts->200)")
    p.add_argument("--concept_indices", default=None,
                   help="Comma-separated 0-indexed columns into the 112-vector. "
                        "Default = the 7 Exp-8 attribute groups (22 concepts).")
    p.add_argument("--data_dir", default="data/class_attr_data_10")
    p.add_argument("--instance_labels_path",
                   default="data/instance_concepts/instance_labels.pt")
    p.add_argument("--out_dir", default="outputs/experiment_8")
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--weight_decay", type=float, default=0.00004)
    p.add_argument("--epochs", "-e", type=int, default=1000)
    p.add_argument("--batch_size", "-b", type=int, default=64)
    p.add_argument("--scheduler_step", type=int, default=1000)
    p.add_argument("--seed", type=int, default=1)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
