# `data/` — datasets and derived labels (not versioned)

Nothing in this folder except this file and
[`class_attr_data_10/description.md`](class_attr_data_10/description.md) is tracked
in git. The raw CUB images, the preprocessed pickles, and the derived label
tensors are large and reproducible, so you build them locally with the steps
below.

Expected layout once populated:

```
data/
├── CUB_200_2011/            # raw Caltech-UCSD Birds-200-2011 (images + annotations)
├── class_attr_data_10/      # standard CBM preprocessed splits (train/val/test .pkl)
│   └── description.md        # format of the .pkl records  ← tracked
├── instance_concepts/       # per-image concept tensors   (built by src/build_instance_labels.py)
├── class_cert/              # 22-d certainty-modulated labels (src/build_class_cert_labels.py)
├── class_cert_112/          # 112-d certainty-modulated labels (src/build_class_cert_labels_112.py)
├── concept_groups_28.json   # concept-group map for test-time intervention
└── soft_labels.json
```

## 1. Raw CUB-200-2011

The Caltech-UCSD Birds-200-2011 dataset: 11,788 images, 200 species, 312 binary
attributes (the project uses the canonical 112-attribute subset). Download it
from the official source and extract into `data/CUB_200_2011/`:

- https://www.vision.caltech.edu/datasets/cub_200_2011/

```bash
mkdir -p data && cd data
# download CUB_200_2011.tgz from the link above, then:
tar -xzf CUB_200_2011.tgz          # creates data/CUB_200_2011/
```

## 2. Preprocessed concept splits (`class_attr_data_10/`)

These are the **standard Concept Bottleneck Models** preprocessed pickles
(class-level concept labels on the 112-attribute selection) from the original CBM
release. See
[`class_attr_data_10/description.md`](class_attr_data_10/description.md) for the
exact record format. Obtain them from the original CBM repo / CodaLab bundle:

- Code & data pointers: https://github.com/yewsiang/ConceptBottleneck
- CUB processed bundle (CodaLab): https://worksheets.codalab.org/worksheets/0x362911581fcd4e048ddfd84f47203fd2

The `img_path` inside each record is an absolute path from the original
preprocessing machine; `src/data.py` re-anchors it to your local
`data/CUB_200_2011/` automatically (see `_resolve_img_path`).

## 3. Derived label tensors

Built from the above by the `src/build_*` scripts (run from the repo root):

```bash
python src/build_instance_labels.py        # → data/instance_concepts/instance_labels.pt
python src/build_class_cert_labels.py      # → data/class_cert/class_cert_labels.pt     (22-d subset)
python src/build_class_cert_labels_112.py  # → data/class_cert_112/class_cert_labels_112.pt (112-d)
```

Default paths these are read from are defined at the top of
[`src/data.py`](../src/data.py).
