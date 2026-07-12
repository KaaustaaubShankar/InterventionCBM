"""
build_class_cert_labels_112.py — Experiment 11 label builder.

Identical logic to build_class_cert_labels.py (Exp 10) but applied to ALL 112
concept columns instead of the 22-concept SUBSET_112.

Three tables, all 112-d, keyed by image_id:

  hard      — plain class binary `attribute_label` (all 112 cols).
  soft      — certainty-modulated: soft_value(b, c) for each of the 112 concepts,
              using the per-image annotator certainty sliced from the 312-long
              `attribute_certainty` via `selected_attr_ids` (the 112→312 mapping).
  shuffled  — leakage control: soft values with the 312-certainty vector permuted
              across images (same marginal, no per-image meaning).

Output (default --out_dir data/class_cert_112):
    class_cert_labels_112.pt — dict:
        {"soft":     {image_id:int -> [112] float},
         "hard":     {image_id:int -> [112] float},
         "shuffled": {image_id:int -> [112] float},
         "subset_112":    [0..111],      # all 112 indices (for API consistency)
         "cert_cols_312": [112 ints],    # selected_attr_ids (0-idx into 312)
         "shuffle_seed":  int}

Usage:
    python src/build_class_cert_labels_112.py
    python src/build_class_cert_labels_112.py --out_dir data/class_cert_112 --shuffle_seed 0
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_cert_entropy import soft_value  # noqa: E402  (reuse the same mapping)

N_ATTRIBUTES = 312
N_CONCEPTS   = 112


def load_records(data_dir: Path, splits: list[str]) -> list[dict]:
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
    """Return (image_ids, hard[N,112], soft[N,112], shuffled[N,112])."""
    records = sorted(records, key=lambda r: int(r["id"]))
    image_ids = np.array([int(r["id"]) for r in records], dtype=np.int64)

    # b: full 112-d class binary
    b = np.array([r["attribute_label"] for r in records], dtype=np.int8)   # [N, 112]

    # Full 312-long per-image certainty
    cert_full = np.array([np.asarray(r["attribute_certainty"]) for r in records],
                         dtype=np.int16)                                    # [N, 312]
    if cert_full.shape[1] != N_ATTRIBUTES:
        raise ValueError(f"attribute_certainty has {cert_full.shape[1]} cols, "
                         f"expected {N_ATTRIBUTES}")

    cert = cert_full[:, cert_cols_312]                                      # [N, 112]
    hard = b.astype(np.float32)
    soft = soft_value(b, cert)                                             # [N, 112]

    # Shuffled control: permute full 312-certainty rows, re-slice, re-modulate
    rng = np.random.default_rng(shuffle_seed)
    perm = rng.permutation(cert_full.shape[0])
    cert_shuf = cert_full[perm][:, cert_cols_312]                           # [N, 112]
    shuffled = soft_value(b, cert_shuf)

    return image_ids, hard, soft, shuffled


def assert_threshold_consistency(soft: np.ndarray, hard: np.ndarray, name: str) -> None:
    crossed = ((soft - 0.5) * (hard - 0.5)) < -1e-9
    n_bad = int(crossed.sum())
    if n_bad:
        raise AssertionError(
            f"{name}: {n_bad} cells cross the 0.5 boundary away from `hard`.")
    off_boundary = np.abs(soft - 0.5) > 1e-9
    recovered = (soft[off_boundary] > 0.5).astype(np.float32)
    if not np.array_equal(recovered, hard[off_boundary]):
        raise AssertionError(f"{name}: thresholding non-guessing cells != hard")


def main(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    out_dir  = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # selected_attr_ids maps the 112-concept index -> 312-certainty column (0-idx)
    sel = np.asarray(json.load(open(args.selected_ids))["selected_attr_ids"])  # [112]
    cert_cols_312 = sel                                                         # use all 112

    print("Loading pkl records (train + val + test)…")
    records = load_records(data_dir, args.splits)
    if not records:
        raise RuntimeError(f"No records found under {data_dir} for splits {args.splits}")
    print(f"  {len(records)} records  |  all 112 concept cols")
    print(f"  312-certainty cols (selected_attr_ids): {cert_cols_312.tolist()}")

    print("Building hard / soft / shuffled tables (112-d)…")
    image_ids, hard, soft, shuffled = build_tables(records, cert_cols_312, args.shuffle_seed)

    assert_threshold_consistency(soft, hard, "soft")
    assert_threshold_consistency(shuffled, hard, "shuffled")

    moved   = float((np.abs(soft - hard) > 1e-6).mean())
    guessing = float((np.abs(soft - 0.5) <= 1e-9).mean())
    print(f"  soft != hard on {moved*100:.1f}% of cells")
    print(f"  exactly-0.5 (guessing) cells: {guessing*100:.1f}%")
    print(f"  mean hard positive rate : {hard.mean():.4f}")
    print(f"  mean soft value         : {soft.mean():.4f}")
    print(f"  mean shuffled value     : {shuffled.mean():.4f}")

    def to_dict(mat: np.ndarray) -> dict[int, list[float]]:
        return {int(iid): mat[i].astype(np.float32).tolist()
                for i, iid in enumerate(image_ids)}

    blob = {
        "soft":     to_dict(soft),
        "hard":     to_dict(hard),
        "shuffled": to_dict(shuffled),
        "subset_112":    list(range(N_CONCEPTS)),   # all 112 (API consistency with Exp 10)
        "cert_cols_312": cert_cols_312.tolist(),
        "shuffle_seed":  int(args.shuffle_seed),
    }
    out_path = out_dir / "class_cert_labels_112.pt"
    torch.save(blob, out_path)
    print(f"  wrote {out_path}  ({len(image_ids)} images, 112-d soft/hard/shuffled)")
    print("Done.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir",     default="data/class_attr_data_10")
    p.add_argument("--selected_ids", default="data/instance_concepts/selected_attr_ids.json",
                   help="JSON produced by build_instance_labels.py; maps 112-concept "
                        "index -> 0-based column in the 312-certainty vector.")
    p.add_argument("--out_dir",      default="data/class_cert_112")
    p.add_argument("--splits",       nargs="+", default=["train", "val", "test"],
                   choices=["train", "val", "test"])
    p.add_argument("--shuffle_seed", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
