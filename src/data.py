from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Callable, Optional

import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

# CUB-200-2011 constants
N_CONCEPTS = 112
N_CLASSES = 200
IMAGE_SIZE = 299  # InceptionV3 expects 299x299

# Concept-label regimes.  "class" = the original class-level majority-vote labels
# stored in the pkls (used by Exp 1-4).  "instance_hard" / "instance_soft" use
# the per-image annotations built by src/build_instance_labels.py (Exp 5).
#
# "class_cert_soft" / "class_cert_hard" / "class_cert_shuffled" (Exp 10) are
# NATIVE-SUBSET sources: the loader returns a prebuilt 22-d concept vector (in
# SUBSET_112 order, keyed by image_id) directly, built by
# src/build_class_cert_labels.py.  Unlike Exp 9 — which stores the 112-d
# attribute_label and slices to 22 with --concept_indices — these are already the
# subset, so n_concepts is 22 and NO column slicing is applied anywhere.
CLASS_CERT_SOURCES = ("class_cert_soft", "class_cert_hard", "class_cert_shuffled")
# Exp 11: same certainty modulation as Exp 10 but over ALL 112 concepts (not the 22-d subset).
# These sources return 112-d vectors so is_native_subset_source() is False for them —
# no concept_indices handling, n_concepts stays 112, identical to "class" in dimension.
CLASS_CERT_112_SOURCES = ("class_cert_soft_112", "class_cert_hard_112", "class_cert_shuffled_112")
CONCEPT_LABEL_SOURCES = ("class", "instance_hard", "instance_soft") + CLASS_CERT_SOURCES + CLASS_CERT_112_SOURCES
DEFAULT_INSTANCE_LABELS_PATH = "data/instance_concepts/instance_labels.pt"
DEFAULT_CLASS_CERT_LABELS_PATH = "data/class_cert/class_cert_labels.pt"
DEFAULT_CLASS_CERT_112_LABELS_PATH = "data/class_cert_112/class_cert_labels_112.pt"

# Process-wide caches so each label table is read from disk only once.
_INSTANCE_LABEL_CACHE: dict[str, dict] = {}
_CLASS_CERT_CACHE: dict[str, dict] = {}
_CLASS_CERT_112_CACHE: dict[str, dict] = {}


def is_native_subset_source(source: str) -> bool:
    """True for sources whose loader already returns the 22-d subset vector.

    Native-subset sources (Exp 10's class_cert_*) carry the bottleneck columns
    natively, so callers must NOT pass --concept_indices and must NOT slice the
    returned vector; n_concepts is len(class_cert_subset()) (= 22).

    Exp 11's class_cert_*_112 sources are full-112-d and are NOT native-subset.
    """
    return source in CLASS_CERT_SOURCES


def _load_instance_labels(path: str | Path, regime: str) -> dict[int, "torch.Tensor"]:
    """Return {image_id: FloatTensor[112]} for 'hard' or 'soft' instance labels."""
    key = str(path)
    if key not in _INSTANCE_LABEL_CACHE:
        blob = torch.load(path)
        _INSTANCE_LABEL_CACHE[key] = blob
    blob = _INSTANCE_LABEL_CACHE[key]
    regime_key = regime.replace("instance_", "")  # instance_hard -> hard
    if regime_key not in blob:
        raise KeyError(f"Instance-label file {path} has no '{regime_key}' table")
    return {int(k): torch.tensor(v, dtype=torch.float32) for k, v in blob[regime_key].items()}


def _load_class_cert_blob(path: str | Path) -> dict:
    """Read (and cache) the Exp 10 class-cert label file produced by build_class_cert_labels.py."""
    key = str(path)
    if key not in _CLASS_CERT_CACHE:
        _CLASS_CERT_CACHE[key] = torch.load(path)
    return _CLASS_CERT_CACHE[key]


def load_class_cert_labels(
    path: str | Path, source: str
) -> dict[int, "torch.Tensor"]:
    """Return {image_id: FloatTensor[22]} for a class_cert_* source (Exp 10).

    ``source`` is one of CLASS_CERT_SOURCES; the regime ('soft'/'hard'/'shuffled')
    selects which of the three prebuilt 22-d tables to return.
    """
    blob = _load_class_cert_blob(path)
    regime_key = source.replace("class_cert_", "")  # class_cert_soft -> soft
    if regime_key not in blob:
        raise KeyError(f"Class-cert file {path} has no '{regime_key}' table")
    return {int(k): torch.tensor(v, dtype=torch.float32) for k, v in blob[regime_key].items()}


def class_cert_subset(path: str | Path = DEFAULT_CLASS_CERT_LABELS_PATH) -> list[int]:
    """The SUBSET_112 columns (0-indexed into the 112-vector) the class_cert tables are built on.

    This is the canonical native bottleneck for Exp 10 (len 22).  Scripts use it
    to set n_concepts, weight imbalance, and record concept_indices downstream so
    the group/certainty mapping stays identical to the builder and TTI.
    """
    return [int(c) for c in _load_class_cert_blob(path)["subset_112"]]


# ── Exp 11: 112-d certainty-modulated class-cert labels ───────────────────────

def _load_class_cert_112_blob(path: str | Path) -> dict:
    """Read (and cache) the Exp 11 class-cert-112 label file produced by
    build_class_cert_labels_112.py."""
    key = str(path)
    if key not in _CLASS_CERT_112_CACHE:
        _CLASS_CERT_112_CACHE[key] = torch.load(path)
    return _CLASS_CERT_112_CACHE[key]


def load_class_cert_112_labels(
    path: str | Path, source: str
) -> dict[int, "torch.Tensor"]:
    """Return {image_id: FloatTensor[112]} for a class_cert_*_112 source (Exp 11).

    ``source`` is one of CLASS_CERT_112_SOURCES; the regime selects the table.
    """
    blob = _load_class_cert_112_blob(path)
    regime_key = source.replace("class_cert_", "").replace("_112", "")  # class_cert_soft_112 -> soft
    if regime_key not in blob:
        raise KeyError(f"Class-cert-112 file {path} has no '{regime_key}' table")
    return {int(k): torch.tensor(v, dtype=torch.float32) for k, v in blob[regime_key].items()}


def _resolve_img_path(raw_path: str, image_root: str | Path) -> Path:
    """Re-anchor an absolute path from the original dataset machine to the
    local image root.

    The pkl files store paths like:
        /juice/.../CUB_200_2011/images/022.Chuck_will_Widow/...jpg
    We strip everything up to and including 'CUB_200_2011' and prepend
    image_root (which should point at the local CUB_200_2011 directory).
    """
    parts = raw_path.replace("\\", "/").split("/")
    try:
        anchor = parts.index("CUB_200_2011")
        relative = "/".join(parts[anchor + 1:])  # images/022.../....jpg
    except ValueError:
        # Fallback: use the basename only
        relative = parts[-1]
    return Path(image_root) / relative


class CUBDataset(Dataset):
    """CUB-200-2011 dataset with concept (attribute) labels.

    Each item returns:
        image       FloatTensor [3, 299, 299]
        class_label int  (0-indexed, 0..199)
        attr_label  FloatTensor [112]  binary concept labels
    """

    def __init__(
        self,
        pkl_paths: list[str | Path],
        image_root: str | Path,
        transform: Optional[Callable] = None,
        concept_label_source: str = "class",
        instance_labels_path: str | Path = DEFAULT_INSTANCE_LABELS_PATH,
        class_cert_labels_path: str | Path = DEFAULT_CLASS_CERT_LABELS_PATH,
        class_cert_112_labels_path: str | Path = DEFAULT_CLASS_CERT_112_LABELS_PATH,
    ):
        """
        Args:
            pkl_paths:   List of .pkl split files (train / val / test).
            image_root:  Local path to the CUB_200_2011 directory
                         (the one that contains the 'images/' subfolder).
            transform:   torchvision transform applied to the PIL image.
                         If None, the standard split-appropriate transform is
                         used (see build_transform()).
            concept_label_source: Which concept targets to return —
                         "class" (original pkl class-level labels, default),
                         "instance_hard"/"instance_soft" (Exp 5, 112-d), or
                         "class_cert_soft"/"class_cert_hard"/"class_cert_shuffled"
                         (Exp 10, native 22-d).
            instance_labels_path: Path to the instance-label table produced by
                         src/build_instance_labels.py (only read for the
                         instance_* sources).
            class_cert_labels_path: Path to the class-cert table produced by
                         src/build_class_cert_labels.py (only read for the
                         class_cert_* sources).
        """
        if concept_label_source not in CONCEPT_LABEL_SOURCES:
            raise ValueError(
                f"concept_label_source must be one of {CONCEPT_LABEL_SOURCES}, "
                f"got {concept_label_source!r}"
            )
        self.image_root = Path(image_root)
        self.is_train = any("train" in str(p) for p in pkl_paths)
        self.concept_label_source = concept_label_source

        self.data: list[dict] = []
        for p in pkl_paths:
            with open(p, "rb") as f:
                self.data.extend(pickle.load(f))

        # Both instance_* and class_cert_* sources resolve to a {image_id: vector}
        # lookup consumed identically by __getitem__; only the source file differs.
        self._instance_labels: Optional[dict] = None
        if concept_label_source in CLASS_CERT_SOURCES:
            self._instance_labels = load_class_cert_labels(
                class_cert_labels_path, concept_label_source)
            _label_src = class_cert_labels_path
            _rebuild = "build_class_cert_labels.py"
        elif concept_label_source in CLASS_CERT_112_SOURCES:
            self._instance_labels = load_class_cert_112_labels(
                class_cert_112_labels_path, concept_label_source)
            _label_src = class_cert_112_labels_path
            _rebuild = "build_class_cert_labels_112.py"
        elif concept_label_source != "class":
            self._instance_labels = _load_instance_labels(
                instance_labels_path, concept_label_source)
            _label_src = instance_labels_path
            _rebuild = "build_instance_labels.py"
        if self._instance_labels is not None:
            missing = [int(r["id"]) for r in self.data
                       if int(r["id"]) not in self._instance_labels]
            if missing:
                raise KeyError(
                    f"{len(missing)} image ids missing from {_label_src} "
                    f"(e.g. {missing[:5]}). Rebuild with {_rebuild}."
                )

        self.transform = transform if transform is not None else build_transform(self.is_train)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        record = self.data[idx]

        # ── image ─────────────────────────────────────────────────────────
        img_path = _resolve_img_path(record["img_path"], self.image_root)
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        # ── labels ────────────────────────────────────────────────────────
        class_label = int(record["class_label"])
        if self._instance_labels is not None:
            attr_label = self._instance_labels[int(record["id"])]
        else:
            attr_label = torch.tensor(record["attribute_label"], dtype=torch.float32)

        return image, class_label, attr_label


def build_transform(is_train: bool) -> T.Compose:
    """Standard InceptionV3 transforms used by the original CBM repo.

    Normalisation: mean=0.5, std=2  (maps [0,1] → [-1, 1]).
    """
    normalize = T.Normalize(mean=[0.5, 0.5, 0.5], std=[2.0, 2.0, 2.0])
    if is_train:
        return T.Compose([
            T.ColorJitter(brightness=32 / 255, saturation=(0.5, 1.5)),
            T.RandomResizedCrop(IMAGE_SIZE),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            normalize,
        ])
    else:
        return T.Compose([
            T.CenterCrop(IMAGE_SIZE),
            T.ToTensor(),
            normalize,
        ])


def find_class_imbalance(pkl_path: str | Path) -> list[float]:
    """Compute per-concept positive-class imbalance weights for BCEWithLogitsLoss.

    Returns a list of length N_CONCEPTS where each value is:
        weight_k = (n_negative_k / n_positive_k)

    This is the weight assigned to the positive class so that the loss treats
    positive and negative examples more equally (matches the original repo's
    'weighted_loss=multiple' mode).
    """
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    n = len(data)
    n_pos = [0] * N_CONCEPTS
    for record in data:
        for k, v in enumerate(record["attribute_label"]):
            n_pos[k] += int(v)

    weights = []
    for k in range(N_CONCEPTS):
        pos = n_pos[k]
        neg = n - pos
        # guard against zero positives (shouldn't happen in CUB but be safe)
        weights.append(neg / pos if pos > 0 else 1.0)
    return weights


def parse_concept_indices(raw: str | None) -> list[int]:
    """Resolve a concept-subset spec into sorted 0-indexed columns of the 112-vector.

    Empty / None  -> all N_CONCEPTS columns (the default full-bottleneck behaviour,
    so callers that don't pass --concept_indices are unaffected).
    A comma-separated string (e.g. "0,1,2,37,38") -> that subset (Exp 9: the 22
    interpretable columns).  Mirrors train_cy_subset.parse_concept_indices but
    defaults to the full set rather than the Exp-8 groups.
    """
    if raw is None or str(raw).strip() == "":
        return list(range(N_CONCEPTS))
    cols = sorted({int(tok) for tok in str(raw).split(",") if tok.strip() != ""})
    if not cols:
        raise ValueError("--concept_indices was given but parsed to an empty set")
    bad = [c for c in cols if not (0 <= c < N_CONCEPTS)]
    if bad:
        raise ValueError(f"concept indices out of range [0,{N_CONCEPTS}): {bad}")
    return cols


def load_data(
    pkl_paths: list[str | Path],
    image_root: str | Path,
    batch_size: int,
    transform: Optional[Callable] = None,
    num_workers: int = 4,
    resampling: bool = False,
    shuffle: Optional[bool] = None,
    drop_last: Optional[bool] = None,
    concept_label_source: str = "class",
    instance_labels_path: str | Path = DEFAULT_INSTANCE_LABELS_PATH,
    class_cert_labels_path: str | Path = DEFAULT_CLASS_CERT_LABELS_PATH,
    class_cert_112_labels_path: str | Path = DEFAULT_CLASS_CERT_112_LABELS_PATH,
) -> DataLoader:
    """Build a DataLoader for one or more pkl split files.

    Args:
        pkl_paths:   List of pkl files to combine (e.g. [train.pkl] or
                     [train.pkl, val.pkl] for retraining).
        image_root:  Local CUB_200_2011 directory.
        batch_size:  Mini-batch size.
        transform:   Optional custom transform; defaults to split-appropriate
                     standard transform.
        num_workers: DataLoader worker processes.
        resampling:  If True, over-sample to balance classes (not yet
                     implemented; kept for API compatibility).
        shuffle:     Override shuffle. Defaults to is_train (filename contains
                     "train"). Set False for deterministic inference/caching.
        drop_last:   Override drop_last. Defaults to is_train. Set False so no
                     samples are dropped during inference/caching.
    """
    dataset = CUBDataset(
        pkl_paths, image_root, transform=transform,
        concept_label_source=concept_label_source,
        instance_labels_path=instance_labels_path,
        class_cert_labels_path=class_cert_labels_path,
        class_cert_112_labels_path=class_cert_112_labels_path,
    )
    is_train = dataset.is_train
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train if shuffle is None else shuffle,
        drop_last=is_train if drop_last is None else drop_last,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return loader
