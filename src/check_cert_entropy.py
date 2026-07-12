"""
check_cert_entropy.py — Experiment 10 Step-0 go/no-go pre-check.

Exp 10's premise is that per-image annotator CERTAINTY varies *within a class*
for the 22-concept subset, so that modulating the (constant) class binary by
certainty produces per-image variation that a fuzzy head (ANFIS/DCNFIS) can
exploit. If certainty is effectively constant within each species for these 22
concepts, the certainty-modulated vectors collapse back to near-identical-per-
class and the mechanism is dead on arrival.

This script computes, on a split (default: train), the within-class variation of
(a) the raw certainty and (b) the *realized soft concept value* under the Exp 10
mapping. (b) is the operative diagnostic: it is exactly what the C->Y head sees.

Mapping (Exp 10, b = class binary in {0,1}, c = per-image certainty in {1..4}):
    4 definitely  -> 1.0 / 0.0
    3 probably    -> 0.7 / 0.3
    2 guessing    -> 0.5 / 0.5
    1 not visible -> keep hard class value (1.0 / 0.0)

The 22-concept subset (Exp 8/9) is given as 0-indexed columns into the 112-vector;
each maps to a 312-certainty column via selected_attr_ids (the canonical 112->312
map). attribute_certainty in the pkl is length 312, indexed by attribute_id - 1.

Usage:
    python src/check_cert_entropy.py
    python src/check_cert_entropy.py --split train --const_tol 0.05
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

# 22-concept subset: 0-indexed columns into the 112-vector (Exp 8/9).
SUBSET_112 = [0, 1, 2, 3, 37, 38, 39, 40, 41, 42, 43, 44, 51, 52, 76, 77,
              86, 87, 88, 99, 100, 101]

# 7 attribute groups (name, positions within the 22-d subset vector).
GROUPS = [
    ("has_bill_shape",   [0, 1, 2, 3]),
    ("has_head_pattern", [4, 5]),
    ("has_breast_color", [6, 7, 8, 9, 10, 11]),
    ("has_bill_length",  [12, 13]),
    ("has_wing_shape",   [14, 15]),
    ("has_tail_pattern", [16, 17, 18]),
    ("has_bill_color",   [19, 20, 21]),
]

CERT_LEVELS = [1, 2, 3, 4]


def soft_value(b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Exp 10 certainty -> soft concept value. b in {0,1}, c in {1..4}, same shape."""
    b = b.astype(np.float32)
    out = np.empty_like(b, dtype=np.float32)
    out[c == 4] = b[c == 4]                       # definitely: 1.0 / 0.0
    out[c == 3] = np.where(b[c == 3] > 0.5, 0.7, 0.3)
    out[c == 2] = 0.5                             # guessing: fully uncertain
    out[c == 1] = b[c == 1]                       # not visible: keep hard value
    # any certainty == 0 (unannotated, shouldn't occur for selected cols) -> hard
    out[(c < 1) | (c > 4)] = b[(c < 1) | (c > 4)]
    return out


def within_class_entropy(cert_col: np.ndarray, classes: np.ndarray,
                         n_classes: int) -> np.ndarray:
    """Per-class Shannon entropy (bits) of certainty levels for one concept column.

    Returns [n_classes] entropy; classes with no images -> nan.
    """
    ent = np.full(n_classes, np.nan, dtype=np.float64)
    for cls in range(n_classes):
        vals = cert_col[classes == cls]
        if vals.size == 0:
            continue
        counts = np.array([(vals == lv).sum() for lv in CERT_LEVELS], dtype=np.float64)
        p = counts[counts > 0] / counts.sum()
        ent[cls] = float(-(p * np.log2(p)).sum())
    return ent


def main(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    sel = json.load(open(Path(args.selected_ids)))["selected_attr_ids"]  # 112 -> 312 (0-idx)
    sel = np.asarray(sel)
    # 22-concept subset -> 312 certainty columns
    cert_cols_312 = sel[np.asarray(SUBSET_112)]                          # [22]

    recs = pickle.load(open(data_dir / f"{args.split}.pkl", "rb"))
    n = len(recs)
    classes = np.array([int(r["class_label"]) for r in recs])
    n_classes = int(classes.max()) + 1

    # b: [n, 22] class binary; cert: [n, 22] per-image certainty
    b = np.array([[r["attribute_label"][j] for j in SUBSET_112] for r in recs],
                 dtype=np.int8)
    cert = np.array([[r["attribute_certainty"][k] for k in cert_cols_312] for r in recs],
                    dtype=np.int8)
    soft = soft_value(b, cert)                                          # [n, 22]

    print("=" * 74)
    print(f"Experiment 10 — within-class certainty pre-check  (split={args.split}, "
          f"n={n}, classes={n_classes})")
    print("=" * 74)

    # ---- overall certainty composition ----
    comp = np.array([(cert == lv).mean() for lv in CERT_LEVELS])
    names = {1: "not-visible", 2: "guessing", 3: "probably", 4: "definitely"}
    print("\nCertainty composition over all (image,concept) cells:")
    for lv, frac in zip(CERT_LEVELS, comp):
        print(f"  {lv} {names[lv]:<12}: {frac*100:5.1f}%")

    # ---- per (class, concept) operative diagnostic: within-class soft std ----
    # within_std[cls, j] = std of soft value across images of class cls for concept j
    within_std = np.full((n_classes, 22), np.nan)
    within_ent = np.full((n_classes, 22), np.nan)
    for cls in range(n_classes):
        mask = classes == cls
        if mask.sum() == 0:
            continue
        within_std[cls] = soft[mask].std(axis=0)
    for j in range(22):
        within_ent[:, j] = within_class_entropy(cert[:, j], classes, n_classes)

    valid = ~np.isnan(within_std)
    mean_soft_std = np.nanmean(within_std)
    mean_cert_ent = np.nanmean(within_ent)
    const_cell_frac = np.nanmean((within_std < args.const_tol).astype(float))
    # how much does the soft label move off the hard class binary at all?
    moved_frac = float((np.abs(soft - b) > 1e-6).mean())

    print("\nWithin-class variation (the mechanism's fuel):")
    print(f"  mean within-class certainty entropy : {mean_cert_ent:.3f} bits "
          f"(0 = constant per class, max {np.log2(4):.2f})")
    print(f"  mean within-class soft-value std    : {mean_soft_std:.4f}")
    print(f"  (class,concept) cells ~constant     : {const_cell_frac*100:5.1f}% "
          f"(soft std < {args.const_tol})")
    print(f"  cells where soft != hard class value: {moved_frac*100:5.1f}% "
          f"(fraction of images the modulation actually moves)")

    # ---- per-concept summary (mean within-class soft std) ----
    per_concept_std = np.nanmean(within_std, axis=0)                    # [22]
    print("\nPer-group within-class soft-value std (mean over classes):")
    for gname, pos in GROUPS:
        gstd = np.nanmean(per_concept_std[pos])
        flag = "  <-- low" if gstd < args.const_tol else ""
        print(f"  {gname:<18}: {gstd:.4f}{flag}")

    n_varying = int((per_concept_std >= args.const_tol).sum())
    print(f"\n  concepts with meaningful within-class variation "
          f"(std >= {args.const_tol}): {n_varying}/22")

    # ---- verdict ----
    print("\n" + "-" * 74)
    go = (mean_soft_std >= args.go_std) and (n_varying >= args.go_concepts)
    if go:
        print(f"VERDICT: GO. Certainty carries within-class signal "
              f"(mean soft std {mean_soft_std:.4f} >= {args.go_std}, "
              f"{n_varying}/22 concepts vary). The Exp 10 mechanism has fuel.")
    else:
        print(f"VERDICT: WEAK / NO-GO. Within-class variation is low "
              f"(mean soft std {mean_soft_std:.4f}, {n_varying}/22 concepts vary). "
              f"Expect Exp 10 to reduce toward the hard-concept (Exp 8/9) result; "
              f"ANFIS is unlikely to separate from linear.")
    print("-" * 74)

    if args.out_json:
        out = {
            "split": args.split, "n_images": n, "n_classes": n_classes,
            "certainty_composition": {names[lv]: float(f) for lv, f in zip(CERT_LEVELS, comp)},
            "mean_within_class_certainty_entropy_bits": float(mean_cert_ent),
            "mean_within_class_soft_std": float(mean_soft_std),
            "constant_cell_fraction": float(const_cell_frac),
            "soft_neq_hard_fraction": moved_frac,
            "per_concept_within_class_soft_std": per_concept_std.tolist(),
            "n_concepts_varying": n_varying,
            "const_tol": args.const_tol, "go_std": args.go_std,
            "go_concepts": args.go_concepts, "verdict_go": bool(go),
        }
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(args.out_json, "w"), indent=2)
        print(f"\nwrote {args.out_json}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", default="data/class_attr_data_10")
    p.add_argument("--selected_ids", default="data/instance_concepts/selected_attr_ids.json")
    p.add_argument("--split", default="train", choices=["train", "val", "test"])
    p.add_argument("--const_tol", type=float, default=0.05,
                   help="soft-value std below this = a 'constant' cell / concept")
    p.add_argument("--go_std", type=float, default=0.05,
                   help="GO threshold on mean within-class soft std")
    p.add_argument("--go_concepts", type=int, default=4,
                   help="GO threshold on # of the 22 concepts that vary")
    p.add_argument("--out_json", default="outputs/exp10/cert_precheck.json")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
