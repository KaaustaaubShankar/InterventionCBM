"""
tti_firing_probe.py — Paired abstain-vs-zero firing-strength probe (Exp 11).

Isolates WHY the DCNFIS head loses more accuracy than the linear head under the
``zero`` visibility policy, by holding the intervention fixed and flipping only
the not-visible handling.

Design (matched pair)
---------------------
For each image we sample ONE group-selection mask and build two Stage-2 input
vectors that are bit-identical except on ``Z = selected ∩ not-visible``:

    x_abstain :  not-visible selected concepts KEEP the Stage-1 prediction p_j
    x_zero    :  not-visible selected concepts are FORCED to 0

So ``Δx = x_zero − x_abstain`` is supported only on Z, with ``Δx_j = −p_j``.
Because the mask is shared, the accuracy gap and every logit change are a
*paired* measurement attributable entirely to zeroing the concepts in Z — no
group-selection variance, and the changed coordinates are known exactly.

DCNFIS decomposition
--------------------
The class logit is ``z_c = logsumexp_r ( s·ω_r + wᵀx + b )`` with
``ω_r = Σ_j −½ β_{jr} (x_j − μ_{jr})²``.  Zeroing concept j perturbs only its own
term, so the true-class logit change splits (exactly for R=1, posterior-weighted
for R>1) into two channels:

    antecedent :  s · Δω        (firing collapse — DCNFIS only)
    consequent :  wᵀΔx          (additive loss — the plain-linear analogue)

The mechanism predicts the antecedent channel carries DCNFIS's *excess* damage
and scales with ``Σ_{j∈Z} ½ β_{jr} μ_{jr}²`` — i.e. it is driven by high-μ
(positive-marker) concepts; negative concepts (μ≈0) contribute ≈0.  The linear
head has no antecedent channel, which is why its ``zero`` gap is smaller.

Outputs (--out_dir)
-------------------
    firing_probe.json     paired accuracy (+ optional 0..N gap sweep), channel
                          split stats, penalty↔antecedent correlation, rule switches
    concept_damage.json   per-concept mean antecedent damage when zeroed (ranked)
    firing_probe.png      paired-acc bars · antecedent-vs-penalty scatter · top concepts

Usage
-----
    python src/tti_firing_probe.py \\
        --stage1_ckpts outputs/exp11/seq/seed_1_linear/stage1/best_model_1.pth \\
        --dcnfis_ckpts outputs/exp11/seq/seed_1_dcnfis_r1/stage2_dcnfis_r1/best_model_1.pth \\
                       outputs/exp11/seq/seed_2_dcnfis_r1/stage2_dcnfis_r1/best_model_2.pth \\
                       outputs/exp11/seq/seed_3_dcnfis_r1/stage2_dcnfis_r1/best_model_3.pth \\
        --dcnfis_num_rules 1 \\
        --linear_ckpts outputs/exp11/seq/seed_1_linear/stage2_linear/best_model_1.pth \\
                       outputs/exp11/seq/seed_2_linear/stage2_linear/best_model_2.pth \\
                       outputs/exp11/seq/seed_3_linear/stage2_linear/best_model_3.pth \\
        --linear_kind linear \\
        --out_dir outputs/exp11/firing_probe

    # Large heads (DCNFIS k=4 vs linear h=512):
    #   --dcnfis_num_rules 4  --linear_kind mlp  --linear_hidden_dim 512
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).parent))

from data import N_CONCEPTS
from tti import (
    build_group_dict, group_concept_matrix, sample_group_mask,
    load_test_gt, class_majority_concepts, predict_concepts,
    load_stage2, build_intervention_values,
)

MODELS = ("dcnfis", "linear")


# ─────────────────────────────────────────────────────────────────────────────
# Matched-pair construction
# ─────────────────────────────────────────────────────────────────────────────

def build_pair(pred: np.ndarray, gt_binary: np.ndarray, certainty: np.ndarray,
               ptl5: np.ndarray, ptl95: np.ndarray, G: np.ndarray,
               n_replace: int, rng: np.random.Generator,
               hard: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (x_abstain, x_zero, Z) for one shared group mask.

    x_abstain and x_zero are identical except on Z = selected ∩ not-visible,
    where abstain keeps the prediction and zero forces 0.
    """
    cmask_groups = sample_group_mask(pred.shape[0], n_replace, G, rng)   # [N,112] bool
    not_visible  = (certainty == 1)

    # Reveal value for SELECTED concepts (percentile map, shared by both policies).
    vals = build_intervention_values(gt_binary, certainty, ptl5, ptl95,
                                     "abstain", hard)                    # not zeroed
    vals_zero = vals.copy()
    vals_zero[not_visible] = 0.0

    # abstain: never intervene on not-visible → they fall through to `pred`.
    cmask_a = cmask_groups & ~not_visible
    x_abstain = np.where(cmask_a, vals, pred).astype(np.float32)

    # zero: intervene on every selected concept; not-visible ones become 0.
    x_zero = np.where(cmask_groups, vals_zero, pred).astype(np.float32)

    Z = cmask_groups & not_visible                                      # [N,112] bool
    return x_abstain, x_zero, Z


@torch.no_grad()
def head_preds(model, X: np.ndarray, device, bs: int = 512) -> np.ndarray:
    """Argmax class prediction of a Stage-2 head over concept-vector rows."""
    Xt = torch.from_numpy(X).float()
    out = []
    for i in range(0, len(Xt), bs):
        out.append(model(Xt[i:i + bs].to(device)).argmax(1).cpu())
    return torch.cat(out).numpy()


# ─────────────────────────────────────────────────────────────────────────────
# DCNFIS antecedent / consequent decomposition (closed form)
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def dcnfis_channel_split(model, x_ab: np.ndarray, x_zero: np.ndarray,
                         labels: np.ndarray, Z: np.ndarray) -> dict:
    """Split the true-class logit change into firing (antecedent) vs additive
    (consequent) channels, exactly (R=1) or posterior-weighted (R>1).

    Returns per-image arrays plus a per-concept antecedent contribution `ante_jm`.
    """
    mu   = model.rule_centers.detach().cpu()                 # (C,R,M)
    beta = F.softplus(model.rule_raw_beta).detach().cpu()    # (C,R,M)
    w    = model.rule_consequent_w.detach().cpu()            # (C,R,M)
    b    = model.rule_consequent_b.detach().cpu()            # (C,R)
    s    = F.softplus(model.raw_gate_scale).detach().cpu().item()

    y   = torch.from_numpy(labels).long()
    muY, betaY, wY, bY = mu[y], beta[y], w[y], b[y]          # (N,R,M)/(N,R)

    a  = torch.from_numpy(x_ab).float().unsqueeze(1)         # (N,1,M)
    z0 = torch.from_numpy(x_zero).float().unsqueeze(1)       # (N,1,M)

    omega_a = (-0.5 * betaY * (a  - muY) ** 2).sum(-1)       # (N,R)
    omega_z = (-0.5 * betaY * (z0 - muY) ** 2).sum(-1)
    cons_a  = (wY * a ).sum(-1) + bY                         # (N,R)
    cons_z  = (wY * z0).sum(-1) + bY

    zeta_a = s * omega_a + cons_a                            # (N,R)
    zeta_z = s * omega_z + cons_z
    zt_a   = torch.logsumexp(zeta_a, -1)                     # (N,) true-class logit
    zt_z   = torch.logsumexp(zeta_z, -1)

    p_a  = torch.softmax(zeta_a, -1)                         # (N,R) rule posterior
    ante = (p_a * s * (omega_z - omega_a)).sum(-1)           # (N,) firing channel
    cons = (p_a * (cons_z - cons_a)).sum(-1)                 # (N,) additive channel

    # Per-concept antecedent contribution (nonzero only on Z), posterior-weighted.
    delta_jr = -0.5 * betaY * ((z0 - muY) ** 2 - (a - muY) ** 2)   # (N,R,M)
    ante_jm  = (p_a.unsqueeze(-1) * s * delta_jr).sum(1)           # (N,M)

    # β·μ² penalty proxy over Z (the dominant term when a_j ≈ μ).
    Zt      = torch.from_numpy(Z).bool().unsqueeze(1)             # (N,1,M)
    pen_r   = (0.5 * betaY * muY ** 2 * Zt).sum(-1)              # (N,R)
    penalty = (p_a * s * pen_r).sum(-1)                          # (N,)

    return {
        "dz_true":     (zt_z - zt_a).numpy(),
        "ante":        ante.numpy(),
        "cons":        cons.numpy(),
        "first_order": (ante + cons).numpy(),
        "penalty":     penalty.numpy(),
        "rule_switch": (zeta_a.argmax(-1) != zeta_z.argmax(-1)).numpy(),
        "ante_jm":     ante_jm.numpy(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def load_names(path: str) -> list[str] | None:
    try:
        return json.load(open(path)).get("names")
    except Exception:
        return None


def main(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    group_dict, mask = build_group_dict(Path(args.attributes_txt))
    G = group_concept_matrix(group_dict)
    n_groups = len(group_dict)
    n_attr = args.n_replace if args.n_replace is not None else n_groups // 2
    print(f"Attribution at n_replace={n_attr} / {n_groups} groups\n")

    stage1 = args.stage1_ckpts
    if len(stage1) == 1:
        stage1 = stage1 * len(args.dcnfis_ckpts)
    assert len(stage1) == len(args.dcnfis_ckpts) == len(args.linear_ckpts), (
        f"got {len(stage1)} stage1, {len(args.dcnfis_ckpts)} dcnfis, "
        f"{len(args.linear_ckpts)} linear ckpts. Provide one stage1 (shared) or "
        "one per seed, and one dcnfis+linear per seed. NOTE: bash brace expansion "
        "seed_{1,2,3}...best_model_{1,2,3} is a 3x3 CROSS product (9 paths); use a "
        "loop so seed N pairs with best_model_N.")

    # Fail fast: verify every checkpoint exists before the (expensive) seed-1 run.
    missing = [p for p in (*stage1, *args.dcnfis_ckpts, *args.linear_ckpts)
               if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(
            "Checkpoint(s) not found — check your paths. If a seed_i directory is "
            "paired with a best_model_j (i != j), your shell brace expansion built a "
            "cross product; use a loop to pair seed N with best_model_N:\n  "
            + "\n  ".join(missing))

    names  = load_names(args.names_json)
    sweep  = list(range(n_groups + 1)) if args.sweep else [n_attr]

    acc  = {m: {"abstain": defaultdict(list), "zero": defaultdict(list),
                "flip": defaultdict(list)} for m in MODELS}
    pool = defaultdict(list)                     # pooled attribution arrays
    dmg_sum = np.zeros(N_CONCEPTS)
    dmg_cnt = np.zeros(N_CONCEPTS)
    fwd_check = []                               # |closed-form − actual| sanity

    for si, (c1, cd, cl) in enumerate(zip(stage1, args.dcnfis_ckpts, args.linear_ckpts)):
        print(f"── seed {si + 1}/{len(args.dcnfis_ckpts)} "
              f"─────────────────────────────────")
        pred = predict_concepts(Path(c1), Path(args.data_dir) / "test.pkl",
                                Path(args.image_root), args.batch_size,
                                args.num_workers, device).numpy()
        gt_concepts, labels, certainty = load_test_gt(
            Path(args.data_dir) / "test.pkl", mask)
        gt_binary = class_majority_concepts(Path(args.data_dir) / "train.pkl")[labels]
        ptl5  = np.percentile(pred, 5, axis=0)
        ptl95 = np.percentile(pred, 95, axis=0)

        dcn = load_stage2(Path(cd), "dcnfis", args.dcnfis_num_rules,
                          args.linear_hidden_dim, device)
        lin = load_stage2(Path(cl), args.linear_kind, 1,
                          args.linear_hidden_dim, device)
        heads = {"dcnfis": dcn, "linear": lin}

        rng = np.random.default_rng(args.seed + si)
        for n in sweep:
            for _ in range(args.n_trials):
                x_ab, x_z, Z = build_pair(pred, gt_binary, certainty,
                                          ptl5, ptl95, G, n, rng,
                                          args.hard_intervention)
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

    # ── aggregate ──────────────────────────────────────────────────────────
    def mean_curve(m, pol):
        return [float(np.mean(acc[m][pol][n])) for n in sweep]

    gap = {m: [float(np.mean(acc[m]["abstain"][n]) - np.mean(acc[m]["zero"][n]))
               for n in sweep] for m in MODELS}

    dz   = np.concatenate(pool["dz_true"])
    ante = np.concatenate(pool["ante"])
    cons = np.concatenate(pool["cons"])
    pen  = np.concatenate(pool["penalty"])
    swi  = np.concatenate(pool["rule_switch"])
    flips = dz < -1e-6            # images the zeroing pushed toward the wrong class

    def safe_corr(x, y):
        if x.std() < 1e-12 or y.std() < 1e-12:
            return 0.0
        return float(np.corrcoef(x, y)[0, 1])

    ante_frac = float(np.abs(ante).mean() /
                      (np.abs(ante).mean() + np.abs(cons).mean() + 1e-12))

    summary = {
        "config": {
            "n_groups": n_groups, "n_replace_attribution": n_attr,
            "sweep": args.sweep, "n_trials": args.n_trials, "seeds": len(args.dcnfis_ckpts),
            "dcnfis_num_rules": args.dcnfis_num_rules,
            "linear_kind": args.linear_kind, "linear_hidden_dim": args.linear_hidden_dim,
        },
        "n_replace_axis": sweep,
        "accuracy": {m: {"abstain": mean_curve(m, "abstain"),
                         "zero": mean_curve(m, "zero"),
                         "flip_correct_to_wrong": mean_curve(m, "flip")}
                     for m in MODELS},
        "abstain_minus_zero_gap": gap,
        "dcnfis_channel_split": {
            "mean_true_logit_change": float(dz.mean()),
            "antecedent_fraction_of_magnitude": ante_frac,
            "mean_antecedent": float(ante.mean()),
            "mean_consequent": float(cons.mean()),
            "corr_penalty_vs_antecedent": safe_corr(pen, ante),
            "rule_switch_rate": float(swi.mean()),
            "rule_switch_rate_on_flips": float(swi[flips].mean()) if flips.any() else 0.0,
            "antecedent_fraction_on_flips": (
                float(np.abs(ante[flips]).mean() /
                      (np.abs(ante[flips]).mean() + np.abs(cons[flips]).mean() + 1e-12))
                if flips.any() else 0.0),
            "closed_form_vs_forward_mae": float(np.mean(fwd_check)),
        },
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "firing_probe.json").write_text(json.dumps(summary, indent=2))

    # Persist per-image attribution arrays so plots can be regenerated (and the
    # antecedent-vs-penalty scatter rebuilt) without re-running the model.
    np.savez(out_dir / "firing_probe_arrays.npz",
             dz=dz, ante=ante, cons=cons, penalty=pen,
             rule_switch=swi.astype(np.int8))

    # ── per-concept damage ranking ─────────────────────────────────────────
    mean_dmg = dmg_sum / np.maximum(dmg_cnt, 1.0)
    order = np.argsort(mean_dmg)                 # most negative (most damaging) first
    concept_damage = [{
        "concept": int(j),
        "name": names[j] if names and j < len(names) else None,
        "mean_antecedent_damage": float(mean_dmg[j]),
        "times_zeroed": int(dmg_cnt[j]),
    } for j in order.tolist()]
    (out_dir / "concept_damage.json").write_text(json.dumps(concept_damage, indent=2))

    # ── figure ─────────────────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))

        # (a) paired accuracy at the attribution n.
        i_at = sweep.index(n_attr)
        xs = np.arange(len(MODELS))
        ab = [mean_curve(m, "abstain")[i_at] for m in MODELS]
        ze = [mean_curve(m, "zero")[i_at] for m in MODELS]
        ax[0].bar(xs - 0.2, ab, 0.4, label="abstain", color="#4C72B0")
        ax[0].bar(xs + 0.2, ze, 0.4, label="zero", color="#C44E52")
        ax[0].set_xticks(xs); ax[0].set_xticklabels(MODELS)
        ax[0].set_ylabel("Top-1 accuracy (%)")
        ax[0].set_title(f"Paired accuracy @ n={n_attr}")
        ax[0].legend()
        for xi, (u, v) in enumerate(zip(ab, ze)):
            ax[0].text(xi, min(u, v) - 3, f"Δ={u - v:.1f}", ha="center", fontsize=9)

        # (b) antecedent channel vs β·μ² penalty (DCNFIS).
        sub = np.random.default_rng(0).choice(len(ante),
                                              size=min(3000, len(ante)), replace=False)
        ax[1].scatter(pen[sub], ante[sub], s=6, alpha=0.3, color="#55A868")
        ax[1].set_xlabel(r"$\sum_{j\in Z}\, s\cdot\frac{1}{2}\beta\mu^2$  (penalty proxy)")
        ax[1].set_ylabel("antecedent Δlogit (firing)")
        ax[1].set_title(f"firing drop vs penalty  (r={safe_corr(pen, ante):.2f})")

        # (c) top damaging concepts.
        topk = order[:15]
        lbls = [(names[j] if names and j < len(names) else str(j)) for j in topk]
        ax[2].barh(range(len(topk)), mean_dmg[topk], color="#55A868")
        ax[2].set_yticks(range(len(topk)))
        ax[2].set_yticklabels(lbls, fontsize=7)
        ax[2].invert_yaxis()
        ax[2].set_xlabel("mean antecedent damage when zeroed")
        ax[2].set_title("Top-15 concepts by firing damage")

        fig.tight_layout()
        fig.savefig(out_dir / "firing_probe.png", dpi=130)
        print(f"Saved {out_dir / 'firing_probe.png'}")
    except Exception as e:                       # plotting is best-effort
        print(f"[plot skipped] {e}")

    # ── console summary ────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    cs = summary["dcnfis_channel_split"]
    print(f"abstain−zero gap @ n={n_attr}:  "
          f"dcnfis={gap['dcnfis'][sweep.index(n_attr)]:.2f}pp  "
          f"linear={gap['linear'][sweep.index(n_attr)]:.2f}pp")
    print(f"DCNFIS antecedent share of |Δlogit|:  overall={cs['antecedent_fraction_of_magnitude']:.2f}  "
          f"on flips={cs['antecedent_fraction_on_flips']:.2f}")
    print(f"corr(penalty β·μ², antecedent Δlogit): {cs['corr_penalty_vs_antecedent']:.3f}")
    print(f"rule-switch rate: {cs['rule_switch_rate']:.3f}  (on flips {cs['rule_switch_rate_on_flips']:.3f})")
    print(f"closed-form vs forward MAE: {cs['closed_form_vs_forward_mae']:.2e}")
    print("=" * 60)
    print(f"Saved {out_dir / 'firing_probe.json'}")
    print(f"Saved {out_dir / 'concept_damage.json'}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Paired abstain-vs-zero firing-strength probe")
    p.add_argument("--stage1_ckpts", nargs="+", required=True,
                   help="Shared soft Stage-1, or one per seed")
    p.add_argument("--dcnfis_ckpts", nargs="+", required=True, help="one per seed")
    p.add_argument("--dcnfis_num_rules", type=int, default=1)
    p.add_argument("--linear_ckpts", nargs="+", required=True, help="one per seed")
    p.add_argument("--linear_kind", choices=["linear", "mlp"], default="linear",
                   help="linear = small (ConceptClassifier); mlp = large (h=512)")
    p.add_argument("--linear_hidden_dim", type=int, default=512)
    p.add_argument("--n_replace", type=int, default=None,
                   help="Groups revealed for the attribution slice (default n_groups//2)")
    p.add_argument("--n_trials", type=int, default=3,
                   help="Paired mask draws per n (shared across policies+models)")
    p.add_argument("--sweep", action="store_true",
                   help="Also compute the abstain/zero accuracy gap across n=0..N")
    p.add_argument("--hard_intervention", action="store_true",
                   help="Reveal with hard 1/0 instead of percentile values "
                        "(cancels in the pair; kept for parity with tti.py)")
    p.add_argument("--names_json",
                   default="data/instance_concepts/selected_attr_ids.json",
                   help="JSON with a 112-long 'names' list for the damage ranking")
    p.add_argument("--data_dir", default="data/class_attr_data_10")
    p.add_argument("--image_root", default="data/CUB_200_2011")
    p.add_argument("--attributes_txt",
                   default="data/CUB_200_2011/attributes/attributes.txt")
    p.add_argument("--out_dir", default="outputs/exp11/firing_probe")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
