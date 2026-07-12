# `class_attr_data_10` — processed CUB concept labels

Post-processed CUB-200-2011 splits used to train the concept bottleneck models.
These are the standard Concept Bottleneck Models (CBM) preprocessed pickles, with
**class-level** concept labels on the canonical **112**-attribute selection.

## Files

| File        | Records | Notes                          |
|-------------|---------|--------------------------------|
| `train.pkl` | 4,796   | training split                 |
| `val.pkl`   | 1,198   | validation split               |
| `test.pkl`  | 5,794   | test split                     |

The three splits sum to 11,788 images — the full CUB-200-2011 dataset.

## Format

Each `.pkl` unpickles to a **`list` of `dict`**, one dict per image:

```python
import pickle
data = pickle.load(open("train.pkl", "rb"))   # list[dict], len == 4796
data[0]                                        # one image record
```

### Record fields

| Key                   | Type        | Shape / range | Meaning |
|-----------------------|-------------|---------------|---------|
| `id`                  | `int`       | 2..11787      | Original CUB `image_id` (1-indexed in CUB). Unique per record, **not** contiguous within a split. |
| `img_path`            | `str`       | —             | **Absolute** path from the original preprocessing machine, e.g. `/juice/scr/.../CUB_200_2011/images/022.Chuck_will_Widow/...jpg`. Re-anchor locally by stripping everything up to and including `CUB_200_2011` and prepending the local image root (see `_resolve_img_path` in [`src/data.py`](../../src/data.py)). |
| `class_label`         | `int`       | 0..199        | Species label, **0-indexed** (200 classes). |
| `attribute_label`     | `list[int]` | length **112**| Binary (0/1) concept vector over the canonical CBM 112-attribute selection. **Class-collapsed**: identical for every image of a given class (per-class majority vote). |
| `attribute_certainty` | `list[int]` | length **312**| Annotator certainty id over the **full 312** CUB attributes: `1`=not visible, `2`=guessing, `3`=probably, `4`=definitely. **Per-image** (varies within a class). |

### Caveats

- **112 vs 312 length mismatch is intentional.** `attribute_label` is already
  masked down to the 112 selected concepts, but `attribute_certainty` is kept at
  the full 312-attribute length. To line certainty up with the concepts, index it
  by the canonical 112-column mask (`CANONICAL_MASK_0IDX` in
  [`src/build_instance_labels.py`](../../src/build_instance_labels.py); see also
  the masking in [`src/tti.py`](../../src/tti.py)).
- The pkls do **not** record *which* 112 of the 312 attributes were selected. That
  selection is the fixed canonical CBM list, recovered/verified in
  `src/build_instance_labels.py`.
- These labels are **class-level** (constant per species). For per-image
  (instance-level) concept labels, see `data/instance_concepts/`.
