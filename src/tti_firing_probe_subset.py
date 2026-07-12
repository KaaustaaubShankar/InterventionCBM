"""
tti_firing_probe_subset.py — Paired abstain-vs-zero firing probe for Exp 10.

Same experiment as tti_firing_probe.py, but for the 22-concept interpretable
SUBSET (Exp 10 / tti_cy_subset.py protocol: 7 groups, native-22 soft Stage-1,
heads auto-loaded from each run's result.json) instead of the full 112-concept /
28-group tti.py protocol used by Exp 11.

Everything downstream of the input vectors is shared with the 112 probe: the
DCNFIS antecedent/consequent decomposition (`dcnfis_channel_split`), the head
forward (`head_preds`), and the concept-name lookup are imported unchanged.  Only
the harness that builds pred / GT / certainty / groups / the matched pair is
swapped for the subset machinery from tti_cy_subset.py.

The paired design is identical: for each image one shared group mask, two input
vectors that differ only on Z = selected ∩ not-visible (abstain keeps the Stage-1
prediction there; zero forces 0).  Reveal on selected-visible concepts uses the
hard class GT (as in tti_cy_subset), which cancels in the pair.

Outputs match the 112 probe exactly, so plot_firing_probe.py renders them as-is:
    firing_probe.json · firing_probe_arrays.npz · concept_damage.json · firing_probe.png

Usage:
    python src/tti_firing_probe_subset.py \\
        --stage1_ckpt outputs/exp10/seq/seed_1_linear/stage1/best_model_1.pth \\
        --dcnfis_run_dirs outputs/exp10/seq/seed_1_dcnfis_r1/stage2_dcnfis_r1 \\
                          outputs/exp10/seq/seed_2_dcnfis_r1/stage2_dcnfis_r1 \\
                          outputs/exp10/seq/seed_3_dcnfis_r1/stage2_dcnfis_r1 \\
        --linear_run_dirs outputs/exp10/seq/seed_1_linear/stage2_linear \\
                          outputs/exp10/seq/seed_2_linear/stage2_linear \\
                          outputs/exp10/seq/seed_3_linear/stage2_linear \\
        --out_dir outputs/exp10/small_firing_probe

    # Large heads (DCNFIS k=4 vs linear h=512): point at the _r4 / _h512 run dirs.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).parent))

from train_cy_subset import load_class_concept_split
from tti_cy_subset import (
    load_run, build_subset_groups, group_membership, sample_group_mask,
    certainty_indices_for_subset, load_test_certainty, build_base_full,
)
from tti_firing_probe import dcnfis_channel_split, head_preds, load_names

MODELS = ("dcnfis", "linear")


def build_pair(base_full: np.ndarray, gt: np.ndarray, certainty: np.ndarray,
               G: np.ndarray, n_replace: int, rng: np.random.Generator
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Matched pair for one shared group mask (subset / hard-GT reveal)."""
    cmask_groups = sample_group_mask(base_full.shape[0], n_replace, G, rng)
    not_visible  = certainty == 1

    interv      = gt.copy()                       # reveal = hard class GT
    interv_zero = interv.copy()
    interv_zero[not_visible] = 0.0

    cmask_a = cmask_groups & ~not_visible         # abstain: skip not-visible
    x_abstain = np.where(cmask_a, interv, base_full).astype(np.float32)
    x_zero    = np.where(cmask_groups, interv_zero, base_full).astype(np.float32)
    Z = cmask_groups & not_visible
    return x_abstain, x_zero, Z


def main(a: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    data_dir = Path(a.data_dir)
    assert len(a.dcnfis_run_dirs) == len(a.linear_run_dirs), \
        "provide one dcnfis and one linear run dir per seed"

    # subset / groups / GT / certainty / start-vector are head-independent → once.
    _, ref = load_run(Path(a.dcnfis_run_dirs[0]), device)
    subset = ref["concept_indices"]
    groups = build_subset_groups(subset)
    G = group_membership(groups, len(subset))
    n_groups = len(groups)
    n_attr = a.n_replace if a.n_replace is not None else n_groups // 2
    print(f"{len(subset)} concepts · {n_groups} groups: {list(groups)} · "
          f"attribution at n={n_attr}\n")

    gt_t, labels_t = load_class_concept_split(data_dir / "test.pkl", subset)
    gt     = gt_t.numpy().astype(np.float32)
    labels = labels_t.numpy()
    cert_idx  = certainty_indices_for_subset(subset, a.attr_ids_json)
    certainty = load_test_certainty(data_dir / "test.pkl", cert_idx)     # [N,22]
    base_full, base_src = build_base_full(a, subset, data_dir, gt.shape[0], device)
    print(f"start vector (n=0): {base_src}  shape={base_full.shape}\n")

    names = load_names(a.names_json)
    sweep = list(range(n_groups + 1)) if a.sweep else [n_attr]

    acc  = {m: {"abstain": defaultdict(list), "zero": defaultdict(list),
                "flip": defaultdict(list)} for m in MODELS}
    pool = defaultdict(list)
    dmg_sum = np.zeros(len(subset))
    dmg_cnt = np.zeros(len(subset))
    fwd_check = []
    cfg_seed = {}

    for si, (dd, ld) in enumerate(zip(a.dcnfis_run_dirs, a.linear_run_dirs)):
        print(f"── seed {si + 1}/{len(a.dcnfis_run_dirs)} ──────────────")
        dcn, rd = load_run(Path(dd), device)
        lin, rl = load_run(Path(ld), device)
        assert rd["concept_indices"] == subset == rl["concept_indices"], \
            "all runs must share the same 22-concept subset"
        if rd["classifier"] != "dcnfis":
            raise ValueError(f"{dd} is not a DCNFIS head (got {rd['classifier']})")
        heads = {"dcnfis": dcn, "linear": lin}
        cfg_seed = {"dcnfis_num_rules": rd.get("num_rules"),
                    "linear_kind": "mlp" if rl.get("hidden_dim") else "linear",
                    "linear_hidden_dim": rl.get("hidden_dim") or 512}

        rng = np.random.default_rng(a.seed + si)
        for n in sweep:
            for _ in range(a.n_trials):
                x_ab, x_z, Z = build_pair(base_full, gt, certainty, G, n, rng)
                for m in MODELS:
                    pa = head_preds(heads[m], x_ab, device)
                    pz = head_preds(heads[m], x_z,  device)
                    acc[m]["abstain"][n].append(float((pa == labels).mean() * 100))
                    acc[m]["zero"][n].append(float((pz == labels).mean() * 100))
                    acc[m]["flip"][n].append(
                        float(((pa == labels) & (pz != labels)).mean() * 100))
                if n == n_attr:
                    sp = dcnfis_channel_split(dcn, x_ab, x_z, labels, Z)
                    for k in ("dz_true", "ante", "cons", "penalty",
                              "rule_switch", "first_order"):
                        pool[k].append(sp[k])
                    dmg_sum += np.where(Z, sp["ante_jm"], 0.0).sum(0)
                    dmg_cnt += Z.sum(0)
                    fwd_check.append(np.abs(sp["first_order"] - sp["dz_true"]).mean())

    # ── aggregate (identical schema to tti_firing_probe.py) ─────────────────
    def curve(m, pol):
        return [float(np.mean(acc[m][pol][n])) for n in sweep]

    gap = {m: [float(np.mean(acc[m]["abstain"][n]) - np.mean(acc[m]["zero"][n]))
               for n in sweep] for m in MODELS}

    dz   = np.concatenate(pool["dz_true"]); ante = np.concatenate(pool["ante"])
    cons = np.concatenate(pool["cons"]);    pen  = np.concatenate(pool["penalty"])
    swi  = np.concatenate(pool["rule_switch"]); flips = dz < -1e-6

    def corr(x, y):
        return 0.0 if x.std() < 1e-12 or y.std() < 1e-12 else float(np.corrcoef(x, y)[0, 1])

    ante_frac = float(np.abs(ante).mean() /
                      (np.abs(ante).mean() + np.abs(cons).mean() + 1e-12))

    summary = {
        "config": {"n_groups": n_groups, "n_replace_attribution": n_attr,
                   "sweep": a.sweep, "n_trials": a.n_trials,
                   "seeds": len(a.dcnfis_run_dirs), "protocol": "exp10_subset22",
                   **cfg_seed},
        "n_replace_axis": sweep,
        "accuracy": {m: {"abstain": curve(m, "abstain"), "zero": curve(m, "zero"),
                         "flip_correct_to_wrong": curve(m, "flip")} for m in MODELS},
        "abstain_minus_zero_gap": gap,
        "dcnfis_channel_split": {
            "mean_true_logit_change": float(dz.mean()),
            "antecedent_fraction_of_magnitude": ante_frac,
            "mean_antecedent": float(ante.mean()), "mean_consequent": float(cons.mean()),
            "corr_penalty_vs_antecedent": corr(pen, ante),
            "rule_switch_rate": float(swi.mean()),
            "rule_switch_rate_on_flips": float(swi[flips].mean()) if flips.any() else 0.0,
            "antecedent_fraction_on_flips": (
                float(np.abs(ante[flips]).mean() /
                      (np.abs(ante[flips]).mean() + np.abs(cons[flips]).mean() + 1e-12))
                if flips.any() else 0.0),
            "closed_form_vs_forward_mae": float(np.mean(fwd_check)),
        },
    }

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "firing_probe.json").write_text(json.dumps(summary, indent=2))
    np.savez(out_dir / "firing_probe_arrays.npz",
             dz=dz, ante=ante, cons=cons, penalty=pen, rule_switch=swi.astype(np.int8))

    mean_dmg = dmg_sum / np.maximum(dmg_cnt, 1.0)
    order = np.argsort(mean_dmg)
    concept_damage = [{
        "concept": int(subset[j]),
        "name": names[subset[j]] if names and subset[j] < len(names) else None,
        "mean_antecedent_damage": float(mean_dmg[j]),
        "times_zeroed": int(dmg_cnt[j]),
    } for j in order.tolist()]
    (out_dir / "concept_damage.json").write_text(json.dumps(concept_damage, indent=2))

    cs = summary["dcnfis_channel_split"]
    i_at = sweep.index(n_attr)
    print("\n" + "=" * 58)
    print(f"abstain−zero gap @ n={n_attr}:  dcnfis={gap['dcnfis'][i_at]:.2f}pp  "
          f"linear={gap['linear'][i_at]:.2f}pp")
    print(f"antecedent share |Δlogit|: {cs['antecedent_fraction_of_magnitude']:.2f}  "
          f"(flips {cs['antecedent_fraction_on_flips']:.2f})")
    print(f"corr(βμ², antecedent): {cs['corr_penalty_vs_antecedent']:.3f}  "
          f"| rule-switch {cs['rule_switch_rate']:.3f}  | split MAE {cs['closed_form_vs_forward_mae']:.2e}")
    print("=" * 58)
    print(f"Saved {out_dir}/firing_probe.json · firing_probe_arrays.npz · concept_damage.json")

    # inline figure via the shared plot script (same schema)
    try:
        from plot_firing_probe import main as plot_main
        plot_main(SimpleNamespace(probe_dir=str(out_dir), out=None))
    except Exception as e:
        print(f"[plot skipped] {e} — run: python src/plot_firing_probe.py --probe_dir {out_dir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage1_ckpt",
                   default="outputs/exp10/seq/seed_1_linear/stage1/best_model_1.pth",
                   help="Shared soft 22-output Stage-1 (native-22 or 112-sliced)")
    p.add_argument("--dcnfis_run_dirs", nargs="+", required=True,
                   help="Exp 10 DCNFIS stage2 run dir(s), one per seed")
    p.add_argument("--linear_run_dirs", nargs="+", required=True,
                   help="Exp 10 linear stage2 run dir(s), one per seed")
    p.add_argument("--n_replace", type=int, default=None,
                   help="Groups revealed for the attribution slice (default n_groups//2)")
    p.add_argument("--n_trials", type=int, default=3)
    p.add_argument("--sweep", action="store_true",
                   help="Also compute the abstain/zero accuracy gap across n=0..N")
    # start-vector controls (passed straight to build_base_full)
    p.add_argument("--no_stage1", action="store_true")
    p.add_argument("--binarize_predictions", action="store_true")
    p.add_argument("--baseline", choices=["mean", "zero"], default="mean")
    p.add_argument("--names_json", default="data/instance_concepts/selected_attr_ids.json")
    p.add_argument("--attr_ids_json", default="data/instance_concepts/selected_attr_ids.json")
    p.add_argument("--data_dir", default="data/class_attr_data_10")
    p.add_argument("--image_root", default="data/CUB_200_2011")
    p.add_argument("--out_dir", default="outputs/exp10/firing_probe")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
