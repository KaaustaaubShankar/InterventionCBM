"""
tti_cy_subset.py — Test-Time Intervention (TTI) for Experiment 8 heads.

Experiment 8 trains a C → Y head directly on a 22-concept interpretable SUBSET of
the class-level GT concept vectors, with NO Stage-1 backbone (see
src/train_cy_subset.py).  Because there is no concept *predictor*, the standard
TTI setup (replace a predicted concept with GT) has nothing to replace — the head
already eats perfect GT concepts.

So we run the natural analog: start from a starting concept vector and
progressively *reveal* the true value of more attribute groups, one group at a
time, measuring top-1 class accuracy.  This traces how much each interpretable
group is worth to the head:

    n_replace = 0          -> every concept = the starting vector
    n_replace = n_groups   -> every concept = GT  (= the Exp 8 test ceiling)

By DEFAULT the n_replace=0 starting vector is the REAL per-image concepts
predicted by a Stage-1 ConceptPredictor (--stage1_ckpt, default Experiment 1's
~96%-concept backbone), sliced to the head's subset.  This makes it a proper
predicted->GT TTI: n_replace=0 is the genuine predicted-concept accuracy.  Stage-1
emits sigmoid probabilities in [0,1] (trained against binary targets, so each is
roughly P(concept present)); we feed those directly (--binarize_predictions
thresholds them at 0.5 instead).

Pass --no_stage1 to start instead from an UNINFORMATIVE constant baseline:
per-concept training mean (--baseline mean) or zeros (--baseline zero).  Needs no
images or backbone inference.

We mirror the repo's tti.py protocol: mode=random, n_trials trials per step,
per-image random group selection, keep the BEST trial (paper convention) and also
report the mean, average curves across seeds, and write a tti.py-compatible
tti_results.json (so n_replace / avg_max_curve line up).

Each --run_dir is an Exp 8 output folder (outputs/experiment_8/seed_<seed>_<tag>/)
containing result.json + best_model_<seed>.pth.  The head architecture and the
exact concept_indices it was trained on are read straight from result.json, so the
intervention is always consistent with training (no manual --num_rules etc.).

Usage:
    # DEFAULT: real predicted->GT TTI driven by Exp 1's Stage-1 backbone
    python src/tti_cy_subset.py \\
        --run_dirs outputs/experiment_8/seed_1_dcnfis_r4 \\
        --out_dir outputs/experiment_8/tti/dcnfis_r4

    # override the Stage-1 checkpoint / average over several head seeds
    python src/tti_cy_subset.py \\
        --run_dirs outputs/experiment_8/seed_1_dcnfis_r4 \\
                   outputs/experiment_8/seed_2_dcnfis_r4 \\
        --stage1_ckpt outputs/exp1/seed_2_linear/stage1/best_model_2.pth \\
        --out_dir outputs/experiment_8/tti/dcnfis_r4

    # reveal-from-baseline instead (no Stage-1, no images)
    python src/tti_cy_subset.py \\
        --run_dirs outputs/experiment_8/seed_1_dcnfis_r4 \\
        --no_stage1 --baseline mean --out_dir outputs/experiment_8/tti/dcnfis_r4
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Reuse the Exp 8 building blocks so the subset/groups/architecture stay in sync.
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_cy_subset import (  # noqa: E402
    CONCEPT_GROUPS, N_CONCEPTS_FULL, build_model, load_class_concept_split,
)


# ─────────────────────────────────────────────────────────────────────────────
# Visibility / annotator certainty (for the abstain / zero / oracle policies)
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_ATTR_IDS_JSON = "data/instance_concepts/selected_attr_ids.json"


def certainty_indices_for_subset(subset: list[int],
                                 attr_ids_json: str = DEFAULT_ATTR_IDS_JSON) -> list[int]:
    """0-based indices into the 312-long ``attribute_certainty`` for each subset column.

    ``subset`` are 0-based columns of the 112-vector (the head's input order).
    selected_attr_ids.json maps every 112-column to its 0-based position in the full
    312 CUB attribute set (attribute_id in attributes.txt = value + 1), so this
    returns the certainty column to read for each of the head's concepts, in order.
    """
    sel = json.loads(Path(attr_ids_json).read_text())["selected_attr_ids"]  # 112 -> 0-based 312
    return [int(sel[c]) for c in subset]


def load_test_certainty(test_pkl: Path, cert_idx_312: list[int]) -> np.ndarray:
    """Per-image annotator certainty [N, len(subset)] for the subset concepts.

    Values: 1=not visible, 2=guessing, 3=probably, 4=definitely. Read from each
    record's 312-long ``attribute_certainty`` (per-image; varies within a class),
    sliced to ``cert_idx_312`` and kept in test.pkl order to match gt/predictions.
    """
    with open(test_pkl, "rb") as f:
        data = pickle.load(f)
    idx = np.asarray(cert_idx_312, dtype=np.int64)
    return np.stack([np.asarray(r["attribute_certainty"])[idx] for r in data]).astype(np.int64)


# ─────────────────────────────────────────────────────────────────────────────
# Groups remapped onto the subset the head was actually trained on
# ─────────────────────────────────────────────────────────────────────────────

def build_subset_groups(concept_indices: list[int]) -> dict[str, list[int]]:
    """Map the Exp 8 attribute groups onto positions in the trained subset vector.

    ``concept_indices`` are 0-indexed columns into the full 112-vector (the order
    the head's input is laid out in).  We translate each CONCEPT_GROUPS entry's
    112-columns into positions 0..len(subset)-1.  Groups with no overlap are
    dropped; any subset column not covered by a named group is collected into an
    "other" group so the sweep still spans all the information the head sees.
    """
    pos_of = {col: j for j, col in enumerate(concept_indices)}
    groups: dict[str, list[int]] = {}
    for name, cols in CONCEPT_GROUPS.items():
        members = [pos_of[c] for c in cols if c in pos_of]
        if members:
            groups[name] = sorted(members)

    covered = {p for ps in groups.values() for p in ps}
    leftover = sorted(set(range(len(concept_indices))) - covered)
    if leftover:
        groups["other"] = leftover
        print(f"Note: {len(leftover)} subset column(s) not in any named group -> "
              f"'other' group: {leftover}")
    return groups


def group_membership(groups: dict[str, list[int]], n_concepts: int) -> np.ndarray:
    """Binary matrix G [n_groups, n_concepts]: G[g, j] = 1 iff position j in group g."""
    G = np.zeros((len(groups), n_concepts), dtype=np.float32)
    for g, members in enumerate(groups.values()):
        G[g, members] = 1.0
    return G


def sample_group_mask(n_samples: int, n_replace: int, G: np.ndarray,
                      rng: np.random.Generator) -> np.ndarray:
    """Boolean concept-reveal mask [N, n_concepts] (vectorized, per-image).

    Each image independently picks ``n_replace`` groups at random — mirrors the
    per-image replace_random in the repo's tti.py.
    """
    n_groups = G.shape[0]
    if n_replace == 0:
        return np.zeros((n_samples, G.shape[1]), dtype=bool)
    scores = rng.random((n_samples, n_groups))
    chosen = np.argpartition(scores, n_replace - 1, axis=1)[:, :n_replace]
    sel = np.zeros((n_samples, n_groups), dtype=np.float32)
    np.put_along_axis(sel, chosen, 1.0, axis=1)
    return (sel @ G) > 0


# ─────────────────────────────────────────────────────────────────────────────
# Head loading (from the run's own result.json)
# ─────────────────────────────────────────────────────────────────────────────

def load_run(run_dir: Path, device: torch.device) -> tuple[nn.Module, dict]:
    """Rebuild the Exp 8 head described by run_dir/result.json and load its ckpt."""
    result_path = run_dir / "result.json"
    if not result_path.exists():
        raise FileNotFoundError(f"{result_path} not found — is this an Exp 8 run dir?")
    res = json.loads(result_path.read_text())

    spec = SimpleNamespace(
        classifier=res["classifier"],
        hidden_dim=res.get("hidden_dim") or 0,
        num_rules=res.get("num_rules") or 1,
        dcnfis_aggregation=res.get("dcnfis_aggregation") or "logsumexp",
    )
    n_concepts = res["n_concepts"]
    model = build_model(spec, n_concepts)

    ckpt = run_dir / f"best_model_{res['seed']}.pth"
    if not ckpt.exists():
        raise FileNotFoundError(f"checkpoint {ckpt} not found")
    model.load_state_dict(torch.load(ckpt, map_location=device))
    return model.to(device).eval(), res


@torch.no_grad()
def top1_acc(model: nn.Module, concepts: np.ndarray, labels: torch.Tensor,
             device: torch.device, batch_size: int = 512) -> float:
    loader = DataLoader(TensorDataset(torch.from_numpy(concepts.astype(np.float32)), labels),
                        batch_size=batch_size, shuffle=False)
    correct = total = 0
    for c, y in loader:
        c, y = c.to(device), y.to(device)
        correct += (model(c).argmax(1) == y).sum().item()
        total += y.size(0)
    return 100.0 * correct / total


# ─────────────────────────────────────────────────────────────────────────────
# Per-seed sweep
# ─────────────────────────────────────────────────────────────────────────────

def run_seed(model: nn.Module, gt: np.ndarray, base_full: np.ndarray,
             labels: torch.Tensor, G: np.ndarray, args,
             device: torch.device,
             interv_vals: np.ndarray | None = None,
             abstain_mask: np.ndarray | None = None,
             ) -> tuple[list[float], list[float], float, float]:
    """Full n_replace = 0..n_groups sweep for one head/seed.

    ``base_full`` is the per-image starting vector [N, n_concepts] — either the
    Stage-1 predicted concepts or a broadcast constant baseline.

    Visibility policy (mirrors tti.py):
      * ``interv_vals`` [N, n_concepts] are the values a revealed concept is set to
        (default = ``gt``; the ``zero`` policy zeroes not-visible cells here).
      * ``abstain_mask`` [N, n_concepts] marks concepts that are NEVER revealed
        (the ``abstain`` policy: not-visible concepts keep their predicted value).
    Defaults reproduce the ``oracle`` policy (reveal GT regardless of visibility).

    Returns (max_curve, mean_curve, baseline_acc, gt_acc).
    """
    n_samples = gt.shape[0]
    n_groups = G.shape[0]
    if interv_vals is None:
        interv_vals = gt
    if abstain_mask is None:
        abstain_mask = np.zeros(gt.shape, dtype=bool)

    baseline_acc = top1_acc(model, base_full, labels, device)   # n_replace = 0
    gt_acc = top1_acc(model, gt, labels, device)                # pure-GT reference

    rng = np.random.default_rng(args.seed)
    max_curve, mean_curve = [], []
    for n_replace in range(n_groups + 1):
        trial_accs = []
        for _ in range(args.n_trials):
            mask = sample_group_mask(n_samples, n_replace, G, rng)  # [N, n_concepts]
            mask = mask & ~abstain_mask        # abstain: never reveal not-visible
            revealed = np.where(mask, interv_vals, base_full)
            trial_accs.append(top1_acc(model, revealed, labels, device))
        max_curve.append(max(trial_accs))
        mean_curve.append(float(np.mean(trial_accs)))
        print(f"  n_replace={n_replace:2d}  max={max_curve[-1]:.2f}  "
              f"mean={mean_curve[-1]:.2f}")
    return max_curve, mean_curve, baseline_acc, gt_acc


# ─────────────────────────────────────────────────────────────────────────────
# Starting (n_replace=0) concept vector
# ─────────────────────────────────────────────────────────────────────────────

def build_base_full(args, subset: list[int], data_dir: Path, n_samples: int,
                    device: torch.device) -> tuple[np.ndarray, str]:
    """Per-image starting concept vector [N, len(subset)] + a label for it.

    By default: the real Stage-1 predicted concepts (sliced to the subset; raw
    sigmoid probabilities, or binarized at 0.5 if --binarize_predictions).  With
    --no_stage1: a broadcast constant baseline (per-concept train mean, or zeros).
    """
    if args.stage1_ckpt and not args.no_stage1:
        ckpt = Path(args.stage1_ckpt)
        if not ckpt.exists():
            raise FileNotFoundError(
                f"Stage-1 checkpoint {ckpt} not found. Pass a valid --stage1_ckpt, "
                f"or --no_stage1 to start from the --baseline constant.")
        from tti import predict_concepts  # lazy: only needs data/image deps here

        # Detect the checkpoint's concept-head width so we handle both a full
        # 112-output Stage-1 (Exp 8: predict 112, then slice) and a native
        # subset-output Stage-1 (Exp 9: predict len(subset) directly, no slice).
        sd = torch.load(ckpt, map_location="cpu")
        head_dim = sd["concept_head.weight"].shape[0]
        if head_dim == len(subset):
            pred = predict_concepts(
                ckpt, data_dir / "test.pkl", Path(args.image_root),
                args.batch_size, args.num_workers, device, len(subset)).numpy()
            pred_sub = pred.astype(np.float32)                       # already subset-wide
            slice_note = "subset-native"
        elif head_dim == N_CONCEPTS_FULL:
            pred = predict_concepts(
                ckpt, data_dir / "test.pkl", Path(args.image_root),
                args.batch_size, args.num_workers, device).numpy()  # [N, 112]
            pred_sub = pred[:, subset].astype(np.float32)           # [N, len(subset)]
            slice_note = "sliced-from-112"
        else:
            raise ValueError(
                f"Stage-1 head width {head_dim} matches neither the subset "
                f"({len(subset)}) nor the full concept set ({N_CONCEPTS_FULL}).")
        if args.binarize_predictions:
            pred_sub = (pred_sub >= 0.5).astype(np.float32)
        space = "binary" if args.binarize_predictions else "prob"
        return pred_sub, f"stage1:{ckpt.name}({space},{slice_note})"

    if args.baseline == "mean":
        tr_c, _ = load_class_concept_split(data_dir / "train.pkl", subset)
        base = tr_c.mean(0).numpy().astype(np.float32)
    else:  # zero
        base = np.zeros(len(subset), dtype=np.float32)
    return np.broadcast_to(base, (n_samples, len(subset))).astype(np.float32), args.baseline


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    # Architecture + subset come from the first run; the rest must agree.
    run_dirs = [Path(d) for d in args.run_dirs]
    _, ref = load_run(run_dirs[0], device)
    subset = ref["concept_indices"]
    tag = ref["tag"]
    for d in run_dirs[1:]:
        res = json.loads((d / "result.json").read_text())
        if res["concept_indices"] != subset or res["classifier"] != ref["classifier"]:
            raise ValueError(f"{d} has a different head/subset than {run_dirs[0]}; "
                             "TTI averages over seeds of the SAME config")

    groups = build_subset_groups(subset)
    G = group_membership(groups, len(subset))
    n_groups = len(groups)
    print(f"Head: {tag} | {len(subset)} concepts in {n_groups} groups: "
          f"{list(groups.keys())}\n")

    # GT subset concepts + labels (test split), and the n_replace=0 starting vector.
    gt, labels_np = load_class_concept_split(data_dir / "test.pkl", subset)
    gt = gt.numpy().astype(np.float32)
    labels = labels_np.clone()
    base_full, baseline_src = build_base_full(args, subset, data_dir, gt.shape[0], device)
    print(f"Starting vector (n_replace=0): {baseline_src}  shape={base_full.shape}\n")

    # ── Visibility policy: per-image annotator certainty over the 22 concepts ──
    # oracle (default) ignores visibility and is identical to the old behavior.
    policy = args.invisible_policy
    interv_vals = gt.copy()
    abstain_mask = np.zeros(gt.shape, dtype=bool)
    if policy != "oracle":
        cert_idx = certainty_indices_for_subset(subset, args.attr_ids_json)
        certainty = load_test_certainty(data_dir / "test.pkl", cert_idx)   # [N, n_concepts]
        not_visible = certainty == 1
        if policy == "zero":
            interv_vals[not_visible] = 0.0      # repo behavior: reveal not-visible as 0
        elif policy == "abstain":
            abstain_mask = not_visible          # paper: never reveal not-visible
        print(f"not-visible (certainty==1): {not_visible.mean() * 100:.1f}% of "
              f"{not_visible.shape[0]}×{not_visible.shape[1]} cells")
    print(f"Visibility policy: {policy}\n")

    per_seed = []
    for i, run_dir in enumerate(run_dirs):
        print(f"========== run {i + 1}/{len(run_dirs)}: {run_dir} ==========")
        model, res = load_run(run_dir, device)
        max_curve, mean_curve, base_acc, gt_acc = run_seed(
            model, gt, base_full, labels, G, args, device, interv_vals, abstain_mask)
        print(f"  [verify] n_replace=0 acc={max_curve[0]:.2f} (start acc={base_acc:.2f})")
        print(f"  [verify] n_replace={n_groups} acc={max_curve[-1]:.2f} "
              f"(GT ceiling={gt_acc:.2f}, train-time test_acc={res.get('test_acc')})\n")
        per_seed.append({
            "run_dir": str(run_dir), "seed": res["seed"],
            "max_curve": max_curve, "mean_curve": mean_curve,
            "baseline_acc": base_acc, "gt_concept_acc": gt_acc,
        })

    avg_max = np.mean([s["max_curve"] for s in per_seed], axis=0).tolist()
    avg_mean = np.mean([s["mean_curve"] for s in per_seed], axis=0).tolist()
    n_replace_axis = list(range(n_groups + 1))

    (out_dir / "results.txt").write_text(
        "".join(f"{n} {a:.4f}\n" for n, a in zip(n_replace_axis, avg_max)))

    summary = {
        "config": {
            "experiment": 8,
            "classifier": ref["classifier"],
            "tag": tag,
            "n_concepts": len(subset),
            "concept_indices": subset,
            "groups": {k: v for k, v in groups.items()},
            "baseline": baseline_src,
            "invisible_policy": policy,
            "stage1_ckpt": None if args.no_stage1 else args.stage1_ckpt,
            "binarize_predictions": args.binarize_predictions,
            "mode": "random",
            "n_trials": args.n_trials,
            "n_groups": n_groups,
            "seed": args.seed,
        },
        "n_replace": n_replace_axis,
        "avg_max_curve": avg_max,
        "avg_mean_curve": avg_mean,
        "per_seed": per_seed,
    }
    (out_dir / "tti_results.json").write_text(json.dumps(summary, indent=2))

    print("=" * 52)
    print(f"Seed-averaged TTI curve (max over trials) — {tag}, start={baseline_src}")
    print("n_replace  accuracy")
    monotonic = True
    for n, a in zip(n_replace_axis, avg_max):
        print(f"  {n:2d}        {a:.2f}")
        if n > 0 and a < avg_max[n - 1] - 1e-9:
            monotonic = False
    print("=" * 52)
    print(f"Roughly monotonic increasing: {monotonic}")
    print(f"Saved {out_dir / 'results.txt'}")
    print(f"Saved {out_dir / 'tti_results.json'}")

    # ── Curve plot ────────────────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4.6))
        for s in per_seed:
            ax.plot(n_replace_axis, s["max_curve"], color="#3a7ebf",
                    linewidth=0.8, alpha=0.3)
        ax.plot(n_replace_axis, avg_max, color="#3a7ebf", linewidth=2.4,
                marker="o", markersize=4, label="max over trials")
        ax.plot(n_replace_axis, avg_mean, color="#e07b39", linewidth=1.8,
                marker="s", markersize=3, linestyle="--", label="mean over trials")
        ax.set_xlabel(f"Groups revealed (of {n_groups})", fontsize=11)
        ax.set_ylabel("Top-1 accuracy (%)", fontsize=11)
        ax.set_title(f"Exp 8 TTI — {tag}  (start={baseline_src}, "
                     f"{len(per_seed)} seed{'s' if len(per_seed) > 1 else ''})",
                     fontsize=12, fontweight="bold")
        ax.set_xlim(left=0)
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.legend(fontsize=10)
        fig.tight_layout()
        fig.savefig(out_dir / "tti_curve.png", dpi=150, bbox_inches="tight")
        print(f"Saved {out_dir / 'tti_curve.png'}")
    except ImportError:
        print("matplotlib not found — skipping plot")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stage-1 predicted->GT Test-Time Intervention for Exp 8 C→Y heads")
    p.add_argument("--run_dirs", nargs="+", required=True,
                   help="Exp 8 run folder(s) (outputs/experiment_8/seed_<seed>_<tag>/), "
                        "one per seed of the SAME head config")
    p.add_argument("--stage1_ckpt",
                   default="outputs/exp1/seed_1_linear/stage1/best_model_1.pth",
                   help="ConceptPredictor checkpoint (DEFAULT: Exp 1 Stage-1). "
                        "n_replace=0 uses its per-image PREDICTED concepts (sliced to "
                        "the head's subset). Pass --no_stage1 for a constant baseline.")
    p.add_argument("--no_stage1", action="store_true",
                   help="Skip Stage-1; start from the --baseline constant instead "
                        "(no images / backbone inference needed).")
    p.add_argument("--binarize_predictions", action="store_true",
                   help="Threshold Stage-1 sigmoid probabilities at 0.5 before feeding "
                        "the head. Default feeds the raw probabilities (standard CBM "
                        "practice; they already live in [0,1], the head's input range).")
    p.add_argument("--baseline", choices=["mean", "zero"], default="mean",
                   help="Starting vector under --no_stage1: 'mean' = per-concept "
                        "train mean (marginal prior, RECOMMENDED); 'zero' = absent")
    p.add_argument("--invisible_policy", choices=["abstain", "zero", "oracle"],
                   default="oracle",
                   help="How to treat not-visible concepts (per-image "
                        "attribute_certainty==1) during the group reveal. "
                        "oracle=ignore visibility, reveal GT (default, == old behavior); "
                        "abstain=never reveal not-visible (keep prediction; paper method); "
                        "zero=reveal not-visible as 0 (repo behavior).")
    p.add_argument("--attr_ids_json", default=DEFAULT_ATTR_IDS_JSON,
                   help="selected_attr_ids.json mapping the 112 columns to 0-based "
                        "312 indices, used to slice attribute_certainty to the subset.")
    p.add_argument("--n_trials", type=int, default=5,
                   help="Random group-selection trials per step (best trial kept)")
    p.add_argument("--data_dir", default="data/class_attr_data_10")
    p.add_argument("--image_root", default="data/CUB_200_2011",
                   help="CUB image root for Stage-1 inference (only with --stage1_ckpt)")
    p.add_argument("--out_dir", default="outputs/experiment_8/tti")
    p.add_argument("--batch_size", type=int, default=64,
                   help="Stage-1 inference batch size (only with --stage1_ckpt)")
    p.add_argument("--num_workers", type=int, default=4,
                   help="Stage-1 dataloader workers (only with --stage1_ckpt)")
    p.add_argument("--seed", type=int, default=0, help="RNG seed for group sampling")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
