"""
build_class_cert_labels.py — Experiment 10 Component 1.

Build the NATIVE 22-d concept labels for Exp 10, keyed by image_id, in SUBSET
order. Three tables are emitted, all on the exact same 22 columns:

  hard      — the plain class binary `attribute_label` sliced to the 22 columns.
              Used for scoring (vs Exp 9's 96.48% Stage-1 ceiling) and as the TTI
              reveal value (one concept -> 1, rest -> 0 per group).
  soft      — the certainty-modulated value `soft_value(b, c)`: the per-image
              annotator certainty `c` softens the constant class binary `b` so
              otherwise-identical-per-class vectors gain instance-level variation.
  shuffled  — the leakage control: soft values computed after permuting each
              image's full 312-certainty vector ACROSS images (one global
              permutation, fixed seed). Same marginal certainty distribution, no
              per-image meaning.

The 312->22 certainty slice (`selected_attr_ids[SUBSET]`) and the `soft_value` /
`SUBSET_112` definitions are imported from src/check_cert_entropy.py so the
mapping lives in exactly one place — it is the only cross-frame dependency, and
tti_cy_subset.py uses the identical slice for the TTI visibility step.

A note on the hard-threshold invariant
---------------------------------------
`soft_value` maps "guessing" (certainty 2) to exactly 0.5 *regardless of b* —
guessing carries no class signal by design. So a naive `soft >= 0.5` threshold
would flip every (b=0, guessing) cell to 1 and disagree with `hard`. Instead the
operative invariant is that soft never crosses 0.5 *away* from its hard label:
for every cell `(soft - 0.5) * (hard - 0.5) >= 0` (guessing sits exactly on the
boundary). That holds exactly and is what we assert; thresholding recovers `hard`
on every non-guessing cell.

Output (default --out_dir data/class_cert):
    class_cert_labels.pt — dict:
        {"soft":     {image_id:int -> [22] float},
         "hard":     {image_id:int -> [22] float},
         "shuffled": {image_id:int -> [22] float},
         "subset_112":    [22 ints],   # SUBSET_112 (0-idx cols into the 112-vector)
         "cert_cols_312": [22 ints],   # selected_attr_ids[SUBSET_112] (0-idx into 312)
         "shuffle_seed":  int}

Usage:
    python src/build_class_cert_labels.py
    python src/build_class_cert_labels.py --out_dir data/class_cert --shuffle_seed 0
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch

# The mapping lives once in check_cert_entropy.py — reuse it verbatim.
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_cert_entropy import soft_value, SUBSET_112  # noqa: E402

N_ATTRIBUTES = 312


def load_records(data_dir: Path, splits: list[str]) -> list[dict]:
    """Collect all pkl records across splits (splits are disjoint -> union)."""
    records: list[dict] = []
    for split in splits:
        p = data_dir / f"{split}.pkl"
        if not p.exists():
            print(f"  [skip] {p} not found")
            continue
        with open(p, "rb") as f:
            records.extend(pickle.load(f))
    return records


def build_tables(records: list[dict], cert_cols_312: np.ndarray,
                 shuffle_seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (image_ids, hard[N,22], soft[N,22], shuffled[N,22]).

    Rows are ordered by ascending image_id for a deterministic shuffle.
    """
    subset = np.asarray(SUBSET_112)
    # Sort by id so the (fixed-seed) cross-image permutation is reproducible.
    records = sorted(records, key=lambda r: int(r["id"]))
    image_ids = np.array([int(r["id"]) for r in records], dtype=np.int64)

    # b: class binary sliced to the 22 columns of the 112-vector.
    b = np.array([[r["attribute_label"][j] for j in subset] for r in records],
                 dtype=np.int8)
    # Full 312-long per-image certainty (needed whole so the shuffle preserves the
    # exact joint certainty vector that gets re-sliced to the 22 columns).
    cert_full = np.array([np.asarray(r["attribute_certainty"]) for r in records],
                         dtype=np.int16)                                   # [N, 312]
    if cert_full.shape[1] != N_ATTRIBUTES:
        raise ValueError(f"attribute_certainty has {cert_full.shape[1]} cols, "
                         f"expected {N_ATTRIBUTES}")

    cert = cert_full[:, cert_cols_312]                                     # [N, 22]
    hard = b.astype(np.float32)
    soft = soft_value(b, cert)                                            # [N, 22]

    # Shuffled control: one global permutation of the 312-certainty across images,
    # then re-slice + re-modulate the SAME true class binary b.
    rng = np.random.default_rng(shuffle_seed)
    perm = rng.permutation(cert_full.shape[0])
    cert_shuf = cert_full[perm][:, cert_cols_312]                          # [N, 22]
    shuffled = soft_value(b, cert_shuf)

    return image_ids, hard, soft, shuffled


def assert_threshold_consistency(soft: np.ndarray, hard: np.ndarray, name: str) -> None:
    """soft must never cross 0.5 away from its hard label (guessing sits at 0.5)."""
    crossed = ((soft - 0.5) * (hard - 0.5)) < -1e-9
    n_bad = int(crossed.sum())
    if n_bad:
        raise AssertionError(
            f"{name}: {n_bad} cells cross the 0.5 boundary away from `hard` "
            f"(soft_value should keep soft on hard's side of 0.5).")
    # Non-boundary cells must threshold exactly to hard.
    off_boundary = np.abs(soft - 0.5) > 1e-9
    recovered = (soft[off_boundary] > 0.5).astype(np.float32)
    if not np.array_equal(recovered, hard[off_boundary]):
        raise AssertionError(f"{name}: thresholding non-guessing cells != hard")


def main(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sel = np.asarray(json.load(open(args.selected_ids))["selected_attr_ids"])  # 112 -> 0-idx 312
    cert_cols_312 = sel[np.asarray(SUBSET_112)]                                # [22]

    print("Loading pkl records (train + val + test)…")
    records = load_records(data_dir, args.splits)
    if not records:
        raise RuntimeError(f"No records found under {data_dir} for splits {args.splits}")
    print(f"  {len(records)} records  |  22-concept subset cols {SUBSET_112}")
    print(f"  312-certainty cols (selected_attr_ids[SUBSET]): {cert_cols_312.tolist()}")

    print("Building hard / soft / shuffled tables…")
    image_ids, hard, soft, shuffled = build_tables(records, cert_cols_312, args.shuffle_seed)

    # ── Invariants ────────────────────────────────────────────────────────────
    assert_threshold_consistency(soft, hard, "soft")
    assert_threshold_consistency(shuffled, hard, "shuffled")

    # ── Diagnostics (sanity that the modulation actually moves things) ─────────
    moved = float((np.abs(soft - hard) > 1e-6).mean())
    guessing = float((np.abs(soft - 0.5) <= 1e-9).mean())
    print(f"  soft != hard on {moved*100:.1f}% of cells "
          f"(certainty modulation's reach; ~36% expected)")
    print(f"  exactly-0.5 (guessing) cells: {guessing*100:.1f}% "
          f"(these alone are unrecoverable by a 0.5 threshold, by design)")
    print(f"  mean hard positive rate : {hard.mean():.4f}")
    print(f"  mean soft value         : {soft.mean():.4f}")
    print(f"  mean shuffled value     : {shuffled.mean():.4f}")

    # ── Save ──────────────────────────────────────────────────────────────────
    def to_dict(mat: np.ndarray) -> dict[int, list[float]]:
        return {int(iid): mat[i].astype(np.float32).tolist()
                for i, iid in enumerate(image_ids)}

    blob = {
        "soft": to_dict(soft),
        "hard": to_dict(hard),
        "shuffled": to_dict(shuffled),
        "subset_112": [int(c) for c in SUBSET_112],
        "cert_cols_312": [int(c) for c in cert_cols_312],
        "shuffle_seed": int(args.shuffle_seed),
    }
    out_path = out_dir / "class_cert_labels.pt"
    torch.save(blob, out_path)
    print(f"  wrote {out_path}  ({len(image_ids)} images, 22-d soft/hard/shuffled)")
    print("Done.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", default="data/class_attr_data_10")
    p.add_argument("--selected_ids", default="data/instance_concepts/selected_attr_ids.json")
    p.add_argument("--out_dir", default="data/class_cert")
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"],
                   choices=["train", "val", "test"])
    p.add_argument("--shuffle_seed", type=int, default=0,
                   help="Fixed seed for the cross-image certainty permutation (control).")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
