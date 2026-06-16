"""
probe_anfis_gate.py — Is the ANFIS rule gate actually input-dependent?

Hypothesis (Exp 5): with M=112 concepts, the firing strength
    rule_weights = mean_m exp(-0.5 ((x_m - center_m)/sigma_m)^2)
is an arithmetic mean over 112 terms, so it barely moves sample-to-sample.
If so the gate is ~constant and ANFIS degenerates into a softly-averaged bank
of linear consequents — i.e. a worse-conditioned linear model. That would
explain why ANFIS never beats the h512 MLP.

This probe loads a trained Stage-1 + ANFIS pair, runs the real predicted
concepts through the gate, and reports:

  1. Across-sample variability of each (class, rule) gate (std, CV).
  2. Antecedent width stats (softplus(log_sigma)) — flat Gaussians => gate ~1.
  3. THE DECISIVE TEST: replace the input-dependent gate with its per-(class,
     rule) mean (a constant gate) and recompute logits. If top-1 accuracy and
     the argmax predictions barely change, the gate provably does nothing.

Usage (hard regime):
    python src/probe_anfis_gate.py \
        --stage1_ckpt outputs/exp5/hard/seed_1_linear/stage1/best_model_1.pth \
        --anfis_ckpt  outputs/exp5/hard/seed_1_anfis_r4/stage2_anfis_r4/best_model_1.pth \
        --num_rules 4
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).parent))

from model import FirstOrderANFISClassifier
from data import N_CLASSES, N_CONCEPTS
from eval_sequential import predict_concepts


@torch.no_grad()
def gate_strengths(model: FirstOrderANFISClassifier, concepts: torch.Tensor) -> torch.Tensor:
    """Recompute rule_weights exactly as in FirstOrderANFISClassifier.forward.

    Returns gate of shape (B, C, R).
    """
    centers = model.rule_centers.unsqueeze(0)                       # (1, C, R, M)
    sigmas = F.softplus(model.rule_log_sigmas).unsqueeze(0) + 1e-6  # (1, C, R, M)
    x = concepts.unsqueeze(1).unsqueeze(2)                          # (B, 1, 1, M)
    membership = torch.exp(-0.5 * ((x - centers) / sigmas).pow(2))  # (B, C, R, M)
    return membership.mean(dim=-1)                                  # (B, C, R)


@torch.no_grad()
def consequents(model: FirstOrderANFISClassifier, concepts: torch.Tensor) -> torch.Tensor:
    """First-order consequent outputs w·x + b, shape (B, C, R)."""
    w = model.rule_consequent_w.unsqueeze(0)   # (1, C, R, M)
    b = model.rule_consequent_b.unsqueeze(0)   # (1, C, R)
    x = concepts.unsqueeze(1).unsqueeze(2)     # (B, 1, 1, M)
    return (w * x).sum(dim=-1) + b             # (B, C, R)


def main(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    data_dir = Path(args.data_dir)

    # ── Predicted concepts (the real pipeline inputs to C→Y) ──────────────────
    print("Running Stage-1 inference on test images…")
    pred_concepts, gt_labels = predict_concepts(
        Path(args.stage1_ckpt), [data_dir / "test.pkl"],
        Path(args.image_root), args.batch_size, args.num_workers, device,
    )
    pred_concepts = pred_concepts.to(device)
    gt_labels = gt_labels.to(device)
    N = pred_concepts.shape[0]
    print(f"  {N} test samples\n")

    # ── Load ANFIS ────────────────────────────────────────────────────────────
    model = FirstOrderANFISClassifier(N_CONCEPTS, N_CLASSES, num_rules=args.num_rules).to(device)
    model.load_state_dict(torch.load(Path(args.anfis_ckpt), map_location=device))
    model.eval()

    # ── 1. Gate variability across samples ────────────────────────────────────
    gate = gate_strengths(model, pred_concepts)          # (B, C, R)
    gate_mean = gate.mean(dim=0)                          # (C, R)  per-gate mean
    gate_std = gate.std(dim=0)                            # (C, R)  across-sample std
    cv = gate_std / (gate_mean + 1e-8)                    # coefficient of variation

    print("=" * 64)
    print("1. RULE-GATE VARIABILITY ACROSS SAMPLES  (gate in (0,1])")
    print("-" * 64)
    print(f"  gate mean   (over all C×R): {gate_mean.mean():.4f}")
    print(f"  gate std    (across-sample, avg over C×R): {gate_std.mean():.5f}")
    print(f"  gate CV     (std/mean,      avg over C×R): {cv.mean():.4f}")
    print(f"  max across-sample std seen for any gate:   {gate_std.max():.5f}")
    q = torch.tensor([0.5, 0.9, 0.99], device=device)
    qs = torch.quantile(gate_std.flatten(), q)
    print(f"  gate-std quantiles  p50/p90/p99: "
          f"{qs[0]:.5f} / {qs[1]:.5f} / {qs[2]:.5f}")
    print("  (std ~0 ⇒ gate is effectively constant ⇒ not input-dependent)\n")

    # ── 2. Antecedent widths — why the gate flattens ──────────────────────────
    sigmas = F.softplus(model.rule_log_sigmas) + 1e-6    # (C, R, M)
    print("=" * 64)
    print("2. ANTECEDENT WIDTHS  sigma = softplus(log_sigma)")
    print("-" * 64)
    print(f"  sigma mean: {sigmas.mean():.3f}   median: {sigmas.median():.3f}")
    print(f"  fraction of sigmas > 1.0 (very flat Gaussian): "
          f"{(sigmas > 1.0).float().mean()*100:.1f}%")
    print("  (input range is [0,1]; sigma≫1 ⇒ membership≈1 everywhere ⇒ flat gate)\n")

    # ── 3. DECISIVE TEST: freeze the gate to a constant ───────────────────────
    cons = consequents(model, pred_concepts)             # (B, C, R)

    logits_real = (gate * cons).sum(dim=-1)              # (B, C)  == model.forward
    logits_frozen = (gate_mean.unsqueeze(0) * cons).sum(dim=-1)  # constant gate

    # sanity: logits_real should match model.forward exactly
    fwd = model(pred_concepts)
    assert torch.allclose(logits_real, fwd, atol=1e-4), "gate recompute mismatch!"

    pred_real = logits_real.argmax(1)
    pred_frozen = logits_frozen.argmax(1)
    acc_real = (pred_real == gt_labels).float().mean().item() * 100
    acc_frozen = (pred_frozen == gt_labels).float().mean().item() * 100
    agree = (pred_real == pred_frozen).float().mean().item() * 100

    print("=" * 64)
    print("3. COUNTERFACTUAL: input-dependent gate  vs  frozen (constant) gate")
    print("-" * 64)
    print(f"  top-1 acc, real gate    : {acc_real:6.2f}%")
    print(f"  top-1 acc, frozen gate  : {acc_frozen:6.2f}%")
    print(f"  Δ acc                   : {acc_frozen - acc_real:+6.2f}pp")
    print(f"  argmax agreement        : {agree:6.2f}%  of samples unchanged")
    print("-" * 64)
    if abs(acc_frozen - acc_real) < 1.0 and agree > 95.0:
        print("  VERDICT: gate is effectively DEAD — freezing it changes almost")
        print("           nothing. ANFIS ≈ averaged linear consequents. More rules")
        print("           will not help; the gating mechanism is the problem.")
    else:
        print("  VERDICT: gate IS doing real work — degeneracy is NOT the cause.")
        print("           Look to optimization / capacity instead.")
    print("=" * 64)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Probe whether the ANFIS rule gate is input-dependent")
    p.add_argument("--stage1_ckpt", required=True)
    p.add_argument("--anfis_ckpt", required=True)
    p.add_argument("--num_rules", type=int, default=4)
    p.add_argument("--data_dir", default="data/class_attr_data_10")
    p.add_argument("--image_root", default="data/CUB_200_2011")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
