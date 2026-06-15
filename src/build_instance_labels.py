"""
build_instance_labels.py — Build INSTANCE-LEVEL concept labels for CUB, aligned
to the SAME 112 attributes used by the existing class-level pkl labels.

Experiments 1-4 train the concept predictor on *class-level* concept labels:
each attribute is the majority vote over all images of the class, so every bird
of a species shares an identical 112-d concept vector.  Experiment 5 instead
uses the raw *per-image* annotations from
    data/CUB_200_2011/attributes/image_attribute_labels_clean.txt
which give, for every (image, attribute), an `is_present` flag and a
`certainty_id` (1=not visible, 2=guessing, 3=probably, 4=definitely).

Two label regimes are produced, both on the exact same 112 attribute columns:

  HARD  — binary present/absent.  A concept is 1 iff it is present AND visible
          (is_present==1 and certainty>=2).  "not visible" (certainty 1) -> 0,
          matching how the class-level labels treat unseen attributes.

  SOFT  — certainty-graded confidence in [0, 1]:
              present & definitely (4) -> 0.95
              present & probably   (3) -> 0.85
              present & guessing   (2) -> 0.65
              not visible (1) / absent -> 0.00
          Thresholding SOFT at 0.5 recovers HARD exactly.

The 112 columns
---------------
The pkl stores a length-112 `attribute_label` per image but not which 112 of the
312 attributes those are.  We use the canonical CBM attribute selection
(CANONICAL_MASK_0IDX below, 0-indexed column positions into the 312 attributes), the same fixed
list the original Concept Bottleneck Models preprocessing used.  We do NOT
re-derive it by majority voting: CBM broke majority-vote ties randomly, so the
class-level values are not reproducible from the raw annotation files.  Instead
we *verify* the list against the stored labels — each selected attribute must be
the best per-class agreement match for its `attribute_label` column — and abort
if the alignment is poor.

Outputs (default --out_dir data/instance_concepts):
    selected_attr_ids.json   — the 112 canonical columns (0-indexed) + names
    instance_labels.pt       — dict:
        {"hard": {image_id:int -> [112] float},
         "soft": {image_id:int -> [112] float},
         "selected_attr_ids": [112 ints, 0-indexed column positions]}

Usage:
    python src/build_instance_labels.py
    python src/build_instance_labels.py --out_dir data/instance_concepts
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch

N_ATTRIBUTES = 312
N_CONCEPTS = 112
N_IMAGES = 11788
N_CLASSES = 200

# Certainty id -> soft confidence for a PRESENT, visible concept.
SOFT_BY_CERTAINTY = {4: 0.95, 3: 0.85, 2: 0.65}

# Canonical CBM 112-attribute selection, in ascending order, matching the column
# order of the stored `attribute_label`.  NOTE: these are 0-INDEXED attribute
# positions (verified empirically against the stored class labels — see
# verify_selected_attr_ids).  The human-readable attribute_id in attributes.txt
# is therefore value + 1.
CANONICAL_MASK_0IDX = [
    1, 4, 6, 7, 10, 14, 15, 20, 21, 23, 25, 29, 30, 35, 36, 38, 40, 44, 45, 50,
    51, 53, 54, 56, 57, 59, 63, 64, 69, 70, 72, 75, 80, 84, 90, 91, 93, 99, 101,
    106, 110, 111, 116, 117, 119, 125, 126, 131, 132, 134, 145, 149, 151, 152,
    153, 157, 158, 163, 164, 168, 172, 178, 179, 181, 183, 187, 188, 193, 194,
    196, 198, 202, 203, 208, 209, 211, 212, 213, 218, 220, 221, 225, 235, 236,
    238, 239, 240, 242, 243, 244, 249, 253, 254, 259, 260, 262, 268, 274, 277,
    283, 289, 292, 293, 294, 298, 299, 304, 305, 308, 309, 310, 311,
]


def load_image_index(image_root: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (image_ids [N], class_label0 [N]) from images.txt.

    class_label0 is 0-indexed (CUB class folder '022.…' -> 21), matching the
    `class_label` field stored in the pkl splits.
    """
    img_ids, classes = [], []
    with open(image_root / "images.txt") as f:
        for line in f:
            iid, rel = line.split()
            img_ids.append(int(iid))
            # rel like '022.Chuck_will_Widow/xxx.jpg' -> class 22 -> 0-indexed 21
            classes.append(int(rel.split(".", 1)[0]) - 1)
    return np.asarray(img_ids), np.asarray(classes)


def load_instance_annotations(image_root: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse image_attribute_labels_clean.txt.

    Returns (is_present, certainty), each shape [N_IMAGES, N_ATTRIBUTES], int8,
    row-indexed by (image_id - 1) and column-indexed by (attribute_id - 1).
    """
    path = image_root / "attributes" / "image_attribute_labels_clean.txt"
    # Columns: image_id attribute_id is_present certainty_id time
    raw = np.loadtxt(path, usecols=(0, 1, 2, 3), dtype=np.int64)
    if raw.shape[0] != N_IMAGES * N_ATTRIBUTES:
        raise ValueError(
            f"Expected {N_IMAGES * N_ATTRIBUTES} rows in clean.txt, got {raw.shape[0]}"
        )
    img_id = raw[:, 0]
    attr_id = raw[:, 1]
    present = raw[:, 2].astype(np.int8)
    cert = raw[:, 3].astype(np.int8)

    is_present = np.zeros((N_IMAGES, N_ATTRIBUTES), dtype=np.int8)
    certainty = np.zeros((N_IMAGES, N_ATTRIBUTES), dtype=np.int8)
    is_present[img_id - 1, attr_id - 1] = present
    certainty[img_id - 1, attr_id - 1] = cert
    return is_present, certainty


def class_majority(is_present: np.ndarray, class_label0: np.ndarray) -> np.ndarray:
    """Per-class majority vote of is_present. Returns [N_CLASSES, N_ATTRIBUTES] {0,1}."""
    maj = np.zeros((N_CLASSES, N_ATTRIBUTES), dtype=np.int8)
    for c in range(N_CLASSES):
        rows = is_present[class_label0 == c]
        maj[c] = (rows.mean(axis=0) >= 0.5).astype(np.int8)
    return maj


def load_class_targets(data_dir: Path) -> np.ndarray:
    """Build a [N_CLASSES, 112] table of the stored class-level attribute_label.

    All images of a class share the same class-level vector, so we just read one
    representative per class across all splits.
    """
    targets: dict[int, list[int]] = {}
    for split in ("train", "val", "test"):
        p = data_dir / f"{split}.pkl"
        if not p.exists():
            continue
        with open(p, "rb") as f:
            for rec in pickle.load(f):
                c = int(rec["class_label"])
                if c not in targets:
                    targets[c] = [int(v) for v in rec["attribute_label"]]
    if len(targets) != N_CLASSES:
        raise ValueError(f"Expected {N_CLASSES} classes, found {len(targets)}")
    return np.stack([np.asarray(targets[c], dtype=np.int8) for c in range(N_CLASSES)])


def verify_selected_attr_ids(
    sel_cols0: np.ndarray,
    maj: np.ndarray,
    class_targets: np.ndarray,
    max_gap_to_best: float = 0.02,
    min_is_best: int = 80,
) -> None:
    """Verify the canonical 112-attribute list aligns with the stored labels.

    CBM's class-level labels are not reproducible exactly (random majority-vote
    tie-breaking on borderline attributes), so we cannot demand exact equality.
    Instead we check *agreement*: each selected attribute's per-class majority
    column should be the best (argmax-agreement) match for its `attribute_label`
    column, and mean agreement across the 112 columns should be near the best
    achievable.  Aborts on a poor or mis-ordered alignment.
    """
    sel_cols0 = np.asarray(sel_cols0)
    if sel_cols0.size != N_CONCEPTS:
        raise ValueError(f"Expected {N_CONCEPTS} indices, got {sel_cols0.size}")
    if not np.all(np.diff(sel_cols0) > 0):
        raise ValueError("Canonical indices must be strictly ascending")

    maj_b = (maj >= 0.5).astype(np.int8)
    agreements = (maj_b[:, sel_cols0] == class_targets).mean(axis=0)  # [112]
    # Best agreement achievable for each column over all 312 attributes.
    best = np.array([
        max((maj_b[:, a] == class_targets[:, p]).mean() for a in range(N_ATTRIBUTES))
        for p in range(N_CONCEPTS)
    ])
    n_is_best = int(np.sum(agreements >= best - 1e-9))

    print(f"  per-column agreement: mean={agreements.mean():.4f} "
          f"min={agreements.min():.4f}  (best achievable mean={best.mean():.4f})")
    print(f"  selected attr is the argmax match for {n_is_best}/{N_CONCEPTS} columns")

    gap = best.mean() - agreements.mean()
    if gap > max_gap_to_best or n_is_best < min_is_best:
        raise RuntimeError(
            f"Canonical index alignment too weak (mean {agreements.mean():.3f}, "
            f"{gap:.3f} below best-achievable, {n_is_best}/{N_CONCEPTS} argmax). "
            "The 112-index list may be mis-indexed or not match this dataset's "
            "column order."
        )


def attribute_names(image_root: Path) -> dict[int, str]:
    names: dict[int, str] = {}
    with open(image_root / "attributes" / "attributes.txt") as f:
        for line in f:
            aid, name = line.split()
            names[int(aid)] = name
    return names


def build_instance_tables(
    is_present: np.ndarray,
    certainty: np.ndarray,
    img_ids: np.ndarray,
    sel_cols0: np.ndarray,
) -> tuple[dict[int, list[float]], dict[int, list[float]]]:
    """Build per-image HARD and SOFT label dicts on the selected 112 columns."""
    sel0 = np.asarray(sel_cols0)
    pres = is_present[:, sel0]      # [N_IMAGES, 112]
    cert = certainty[:, sel0]       # [N_IMAGES, 112]

    visible_present = (pres == 1) & (cert >= 2)

    hard = visible_present.astype(np.float32)

    soft = np.zeros_like(hard, dtype=np.float32)
    for cval, conf in SOFT_BY_CERTAINTY.items():
        soft[visible_present & (cert == cval)] = conf

    hard_d = {int(iid): hard[i].tolist() for i, iid in enumerate(img_ids)}
    soft_d = {int(iid): soft[i].tolist() for i, iid in enumerate(img_ids)}
    return hard_d, soft_d


def verify_id_mapping(data_dir: Path, image_root: Path) -> None:
    """Confirm that pkl record `id` is the CUB image_id (paths agree)."""
    id2rel = {}
    with open(image_root / "images.txt") as f:
        for line in f:
            iid, rel = line.split()
            id2rel[int(iid)] = rel
    checked = 0
    for split in ("train", "val", "test"):
        p = data_dir / f"{split}.pkl"
        if not p.exists():
            continue
        with open(p, "rb") as f:
            for rec in pickle.load(f)[:50]:
                rel = id2rel[int(rec["id"])]
                if Path(rel).name != Path(rec["img_path"]).name:
                    raise RuntimeError(
                        f"pkl id {rec['id']} maps to {rel} but record path is "
                        f"{rec['img_path']} — id is NOT the CUB image_id."
                    )
                checked += 1
    print(f"  id-mapping check OK ({checked} records: pkl 'id' == CUB image_id)")


def main(args: argparse.Namespace) -> None:
    image_root = Path(args.image_root)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Verifying pkl id ↔ CUB image_id mapping…")
    verify_id_mapping(data_dir, image_root)

    print("Loading image index (images.txt)…")
    img_ids, class_label0 = load_image_index(image_root)

    print("Parsing instance annotations (image_attribute_labels_clean.txt)…")
    is_present, certainty = load_instance_annotations(image_root)

    print("Recomputing per-class majority vote…")
    maj = class_majority(is_present, class_label0)

    print("Loading stored class-level targets from pkl…")
    class_targets = load_class_targets(data_dir)

    print("Verifying canonical 112 attribute columns against stored labels…")
    sel_cols0 = np.asarray(CANONICAL_MASK_0IDX)          # 0-indexed columns
    selected = sel_cols0.tolist()                        # 0-indexed column positions
    verify_selected_attr_ids(sel_cols0, maj, class_targets)
    print(f"  using {len(selected)} canonical 0-indexed columns")
    print(f"  first 8 cols: {selected[:8]}  …  last 4: {selected[-4:]}")

    print("Building instance-level HARD and SOFT label tables…")
    hard_d, soft_d = build_instance_tables(is_present, certainty, img_ids, sel_cols0)

    # Sanity: thresholding soft at 0.5 must equal hard.
    any_id = next(iter(hard_d))
    h = np.asarray(hard_d[any_id]); s = np.asarray(soft_d[any_id])
    assert np.array_equal((s >= 0.5).astype(np.float32), h), "soft>=0.5 != hard"

    # Report how different instance labels are from class labels (positive rate).
    hard_pos = np.mean([np.mean(v) for v in hard_d.values()])
    soft_mean = np.mean([np.mean(v) for v in soft_d.values()])
    print(f"  mean HARD positive rate : {hard_pos:.4f}")
    print(f"  mean SOFT value         : {soft_mean:.4f}")

    names = attribute_names(image_root)  # attributes.txt is 1-indexed
    ids_path = out_dir / "selected_attr_ids.json"
    with open(ids_path, "w") as f:
        json.dump(
            {
                "selected_attr_ids": selected,
                "indexing": ("0-based column positions into the 312 CUB "
                             "attributes; attribute_id in attributes.txt = value + 1"),
                "names": [names[c0 + 1] for c0 in selected],
                "soft_by_certainty": SOFT_BY_CERTAINTY,
            },
            f,
            indent=2,
        )
    print(f"  wrote {ids_path}")

    labels_path = out_dir / "instance_labels.pt"
    torch.save(
        {"hard": hard_d, "soft": soft_d, "selected_attr_ids": selected},
        labels_path,
    )
    print(f"  wrote {labels_path}  ({len(hard_d)} images)")
    print("Done.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", default="data/class_attr_data_10")
    p.add_argument("--image_root", default="data/CUB_200_2011")
    p.add_argument("--out_dir", default="data/instance_concepts")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
