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
    ):
        """
        Args:
            pkl_paths:   List of .pkl split files (train / val / test).
            image_root:  Local path to the CUB_200_2011 directory
                         (the one that contains the 'images/' subfolder).
            transform:   torchvision transform applied to the PIL image.
                         If None, the standard split-appropriate transform is
                         used (see build_transform()).
        """
        self.image_root = Path(image_root)
        self.is_train = any("train" in str(p) for p in pkl_paths)

        self.data: list[dict] = []
        for p in pkl_paths:
            with open(p, "rb") as f:
                self.data.extend(pickle.load(f))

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


def load_data(
    pkl_paths: list[str | Path],
    image_root: str | Path,
    batch_size: int,
    transform: Optional[Callable] = None,
    num_workers: int = 4,
    resampling: bool = False,
    shuffle: Optional[bool] = None,
    drop_last: Optional[bool] = None,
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
    dataset = CUBDataset(pkl_paths, image_root, transform=transform)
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
