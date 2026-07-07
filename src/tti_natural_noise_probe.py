"""
tti_natural_noise_probe.py — Natural-noise firing-strength probe.

Adapts ``tti_firing_probe.py`` from the *zeroing* trigger to the *natural
Stage-1 noise* trigger.  Instead of holding the intervention fixed and flipping
not-visible handling (abstain vs zero), the matched pair here is:

    x_gt   :  exp11's soft percentile-mapped class-majority GT reference,
              v_j = (1−c_j)·ptl5_j + c_j·ptl95_j (clamped), on every concept
    x_pred :  the actual Stage-1 predicted concept vector p_j        (noisy)

so ``Δx = x_pred − x_gt`` is supported on *every* concept with ``Δx_j = p_j − v_j``
— the raw Stage-1 prediction error, measured against the same reference geometry
exp11 uses (probability space, not hard 0/1).  The pair is per-image and shares the same
GT reference, so the true-class logit change is a paired measurement of the
degradation caused purely by feeding predicted (noisy) concepts instead of GT.

Part 1 — same-mechanism test
----------------------------
Reusing the exact closed-form split from ``tti_firing_probe`` (imported), the
true-class logit change ``Δz = z_c(pred) − z_c(GT)`` decomposes into

    antecedent :  s · Δω        (firing collapse — DCNFIS only)
    consequent :  wᵀΔx          (additive loss — the plain-linear analogue)

If the antecedent channel still eats ~90%+ of the degradation under natural
noise, it is the SAME firing-collapse failure mode as zeroing — just a different
trigger.  The linear head has no antecedent channel, which is why its GT→pred
accuracy drop is smaller.

Part 2 — compounding test
-------------------------
For each concept j we compute:

    acc_j   :  Stage-1 accuracy  = mean_i 1[ round(p_ij) == c_ij ]   (the 88–99%,
               mean ~95% per-concept accuracy panel)
    beta_j  :  per-concept rule tightness, reduced EXACTLY the way the existing
               probe already touches β: gathered at the TRUE class, posterior-
               weighted over rules (clean-input posterior), averaged over images.

If the noisiest Stage-1 concepts (high error_j = 1 − acc_j) also carry the
tightest / highest-β rule terms, ``corr(error_j, beta_j) > 0`` is the smoking gun
that Stage-1 noise and Stage-2 confidence compound.

Outputs (--out_dir)
-------------------
    natural_noise_probe.json    paired GT-vs-pred accuracy, channel split stats,
                                per-concept accuracy↔β correlation
    concept_damage.json         per-concept mean antecedent damage (ranked)
    concept_acc_beta.json       per-concept acc_j, error_j, beta_j (for the scatter)
    natural_noise_probe.png     acc bars · antecedent-vs-consequent · error_j vs β_j

Usage
-----
    python src/tti_natural_noise_probe.py \\
        --stage1_ckpts outputs/exp11/seq/seed_1_linear/stage1/best_model_1.pth \\
        --dcnfis_ckpts outputs/exp11/seq/seed_{1,2,3}_dcnfis_r1/stage2_dcnfis_r1/best_model_{1,2,3}.pth \\
        --dcnfis_num_rules 1 \\
        --linear_ckpts outputs/exp11/seq/seed_{1,2,3}_linear/stage2_linear/best_model_{1,2,3}.pth \\
        --linear_kind linear \\
        --out_dir outputs/exp11/natural_noise_probe
    # (pair seed N with best_model_N via a loop; brace expansion is a cross product)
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
    build_group_dict, group_concept_matrix,
    load_test_gt, class_majority_concepts, predict_concepts, load_stage2,
    build_intervention_values,
)
# Reuse the *identical* closed-form channel split and forward head from the
# zeroing probe so Part 1 is guaranteed to be the same decomposition.
from tti_firing_probe import dcnfis_channel_split, head_preds

MODELS = ("dcnfis", "linear")


# ─────────────────────────────────────────────────────────────────────────────
# Per-concept β  (reduced exactly how the existing probe touches β:
#   gather at the true class → posterior-weight over rules → average over images)
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def per_concept_beta(model, x_ref: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """β_j (M,): true-class-gathered, posterior-weighted over rules, image-mean.

    The rule posterior is taken on the CLEAN reference input x_ref (= GT), matching
    ``dcnfis_channel_split`` which weights everything by p_a computed on x_ab.
    """
    mu   = model.rule_centers.detach().cpu()                 # (C,R,M)
    beta = F.softplus(model.rule_raw_beta).detach().cpu()    # (C,R,M)
    b    = model.rule_consequent_b.detach().cpu()            # (C,R)
    w    = model.rule_consequent_w.detach().cpu()            # (C,R,M)
    s    = F.softplus(model.raw_gate_scale).detach().cpu().item()

    y = torch.from_numpy(labels).long()
    muY, betaY, wY, bY = mu[y], beta[y], w[y], b[y]          # (N,R,M)/(N,R)

    a = torch.from_numpy(x_ref).float().unsqueeze(1)         # (N,1,M)
    omega_a = (-0.5 * betaY * (a - muY) ** 2).sum(-1)        # (N,R)
    cons_a  = (wY * a).sum(-1) + bY                          # (N,R)
    p_a = torch.softmax(s * omega_a + cons_a, -1)            # (N,R) rule posterior

    beta_j = (p_a.unsqueeze(-1) * betaY).sum(1).mean(0)      # (M,)
    return beta_j.numpy()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def load_names(path: str) -> list[str] | None:
    try:
        return json.load(open(path)).get("names")
    except Exception:
        return None


def safe_corr(x, y):
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y):
    xr = np.argsort(np.argsort(x))
    yr = np.argsort(np.argsort(y))
    return safe_corr(xr.astype(float), yr.astype(float))


def main(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    group_dict, mask = build_group_dict(Path(args.attributes_txt))
    _ = group_concept_matrix(group_dict)   # kept for parity; masks not needed here

    stage1 = args.stage1_ckpts
    if len(stage1) == 1:
        stage1 = stage1 * len(args.dcnfis_ckpts)
    assert len(stage1) == len(args.dcnfis_ckpts) == len(args.linear_ckpts), (
        f"got {len(stage1)} stage1, {len(args.dcnfis_ckpts)} dcnfis, "
        f"{len(args.linear_ckpts)} linear ckpts. Provide one stage1 (shared) or one "
        "per seed, and one dcnfis+linear per seed. NOTE: bash brace expansion "
        "seed_{1,2,3}...best_model_{1,2,3} is a 3x3 CROSS product (9 paths); use a "
        "loop so seed N pairs with best_model_N.")

    missing = [p for p in (*stage1, *args.dcnfis_ckpts, *args.linear_ckpts)
               if not Path(p).exists()]
    if missing:
        raise FileNotFoundError("Checkpoint(s) not found:\n  " + "\n  ".join(missing))

    names = load_names(args.names_json)

    # accuracy: feeding GT vs feeding pred (per head), plus GT-correct→pred-wrong flip.
    acc = {m: {"gt": [], "pred": [], "flip": []} for m in MODELS}
    pool = defaultdict(list)                       # pooled per-image attribution
    dmg_sum = np.zeros(N_CONCEPTS)
    dmg_cnt = np.zeros(N_CONCEPTS)
    fwd_check = []

    # Part 2 accumulators (averaged over seeds).
    err_sum = np.zeros(N_CONCEPTS)                 # per-concept Stage-1 error rate
    beta_sum = np.zeros(N_CONCEPTS)                # per-concept β_j
    n_seeds = len(args.dcnfis_ckpts)

    for si, (c1, cd, cl) in enumerate(zip(stage1, args.dcnfis_ckpts, args.linear_ckpts)):
        print(f"── seed {si + 1}/{n_seeds} ─────────────────────────────────")
        pred = predict_concepts(Path(c1), Path(args.data_dir) / "test.pkl",
                                Path(args.image_root), args.batch_size,
                                args.num_workers, device).numpy()
        _, labels, certainty = load_test_gt(Path(args.data_dir) / "test.pkl", mask)
        gt_binary = class_majority_concepts(Path(args.data_dir) / "train.pkl")[labels]
        ptl5  = np.percentile(pred, 5, axis=0)
        ptl95 = np.percentile(pred, 95, axis=0)

        # Clean reference = exp11's soft percentile-mapped GT on ALL concepts
        # (abstain policy leaves vals untouched: vals = (1-gt)*ptl5 + gt*ptl95, clamped).
        x_gt   = build_intervention_values(gt_binary, certainty, ptl5, ptl95,
                                           "abstain", hard=False)
        x_pred = pred.astype(np.float32)           # natural-noise input
        Z_all  = np.ones_like(x_gt, dtype=bool)    # every concept participates

        dcn = load_stage2(Path(cd), "dcnfis", args.dcnfis_num_rules,
                          args.linear_hidden_dim, device)
        lin = load_stage2(Path(cl), args.linear_kind, 1,
                          args.linear_hidden_dim, device)
        heads = {"dcnfis": dcn, "linear": lin}

        # Part 1 — accuracy + channel split (GT reference → pred perturbation).
        for m in MODELS:
            pg = head_preds(heads[m], x_gt,   device)
            pp = head_preds(heads[m], x_pred, device)
            acc[m]["gt"].append(float((pg == labels).mean() * 100))
            acc[m]["pred"].append(float((pp == labels).mean() * 100))
            acc[m]["flip"].append(
                float(((pg == labels) & (pp != labels)).mean() * 100))

        sp = dcnfis_channel_split(dcn, x_gt, x_pred, labels, Z_all)
        for k in ("dz_true", "ante", "cons", "first_order", "rule_switch"):
            pool[k].append(sp[k])
        dmg_sum += np.where(Z_all, sp["ante_jm"], 0.0).sum(0)
        dmg_cnt += Z_all.sum(0)
        fwd_check.append(np.abs(sp["first_order"] - sp["dz_true"]).mean())

        # Part 2 — per-concept Stage-1 error and per-concept β.
        pred_bin = (pred >= 0.5).astype(np.float32)
        err_sum += (pred_bin != gt_binary).mean(0)          # error rate per concept
        beta_sum += per_concept_beta(dcn, x_gt, labels)

    # ── aggregate Part 1 ─────────────────────────────────────────────────────
    dz    = np.concatenate(pool["dz_true"])
    ante  = np.concatenate(pool["ante"])
    cons  = np.concatenate(pool["cons"])
    swi   = np.concatenate(pool["rule_switch"])
    flips = dz < -1e-6                                       # noise pushed toward wrong class

    ante_frac = float(np.abs(ante).mean() /
                      (np.abs(ante).mean() + np.abs(cons).mean() + 1e-12))
    ante_frac_flips = (
        float(np.abs(ante[flips]).mean() /
              (np.abs(ante[flips]).mean() + np.abs(cons[flips]).mean() + 1e-12))
        if flips.any() else 0.0)

    def mean_acc(m, k):
        return float(np.mean(acc[m][k]))

    # ── aggregate Part 2 ─────────────────────────────────────────────────────
    err_j  = err_sum / n_seeds                              # per-concept error rate
    accj   = 1.0 - err_j                                    # per-concept accuracy
    beta_j = beta_sum / n_seeds
    r_err_beta  = safe_corr(err_j, beta_j)
    r_acc_beta  = safe_corr(accj, beta_j)
    rho_err_beta = spearman(err_j, beta_j)

    summary = {
        "config": {
            "gt_reference": "class_majority", "n_concepts": int(N_CONCEPTS),
            "seeds": n_seeds, "dcnfis_num_rules": args.dcnfis_num_rules,
            "linear_kind": args.linear_kind, "linear_hidden_dim": args.linear_hidden_dim,
        },
        "accuracy_gt_vs_pred": {
            m: {"feed_gt": mean_acc(m, "gt"), "feed_pred": mean_acc(m, "pred"),
                "drop_pp": mean_acc(m, "gt") - mean_acc(m, "pred"),
                "flip_correct_to_wrong": mean_acc(m, "flip")}
            for m in MODELS},
        "dcnfis_channel_split": {
            "mean_true_logit_change": float(dz.mean()),
            "antecedent_fraction_of_magnitude": ante_frac,
            "antecedent_fraction_on_flips": ante_frac_flips,
            "mean_antecedent": float(ante.mean()),
            "mean_consequent": float(cons.mean()),
            "rule_switch_rate": float(swi.mean()),
            "rule_switch_rate_on_flips": float(swi[flips].mean()) if flips.any() else 0.0,
            "closed_form_vs_forward_mae": float(np.mean(fwd_check)),
        },
        "stage1_accuracy_per_concept": {
            "mean": float(accj.mean() * 100), "min": float(accj.min() * 100),
            "max": float(accj.max() * 100),
        },
        "compounding_test": {
            "corr_error_vs_beta_pearson": r_err_beta,
            "corr_error_vs_beta_spearman": rho_err_beta,
            "corr_accuracy_vs_beta_pearson": r_acc_beta,
        },
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "natural_noise_probe.json").write_text(json.dumps(summary, indent=2))

    np.savez(out_dir / "natural_noise_probe_arrays.npz",
             dz=dz, ante=ante, cons=cons, rule_switch=swi.astype(np.int8),
             err_j=err_j, beta_j=beta_j)

    # per-concept antecedent damage ranking
    mean_dmg = dmg_sum / np.maximum(dmg_cnt, 1.0)
    order = np.argsort(mean_dmg)
    (out_dir / "concept_damage.json").write_text(json.dumps([{
        "concept": int(j), "name": names[j] if names and j < len(names) else None,
        "mean_antecedent_damage": float(mean_dmg[j]),
    } for j in order.tolist()], indent=2))

    # per-concept accuracy vs β (for the smoking-gun scatter)
    (out_dir / "concept_acc_beta.json").write_text(json.dumps([{
        "concept": int(j), "name": names[j] if names and j < len(names) else None,
        "stage1_accuracy": float(accj[j] * 100), "error_rate": float(err_j[j]),
        "beta": float(beta_j[j]),
    } for j in np.argsort(-beta_j).tolist()], indent=2))

    # ── figure ───────────────────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))

        # (a) GT vs pred accuracy per head
        xs = np.arange(len(MODELS))
        gt = [mean_acc(m, "gt") for m in MODELS]
        pr = [mean_acc(m, "pred") for m in MODELS]
        ax[0].bar(xs - 0.2, gt, 0.4, label="feed GT", color="#4C72B0")
        ax[0].bar(xs + 0.2, pr, 0.4, label="feed pred", color="#C44E52")
        ax[0].set_xticks(xs); ax[0].set_xticklabels(MODELS)
        ax[0].set_ylabel("Top-1 accuracy (%)")
        ax[0].set_title("Accuracy: GT vs natural-noise (pred)")
        ax[0].legend()
        for xi, (u, v) in enumerate(zip(gt, pr)):
            ax[0].text(xi, min(u, v) - 3, f"Δ={u - v:.1f}", ha="center", fontsize=9)

        # (b) antecedent vs consequent per image (degradation only)
        neg = dz < -1e-6
        sub_pool = np.where(neg)[0]
        sub = (np.random.default_rng(0).choice(sub_pool,
               size=min(3000, len(sub_pool)), replace=False)
               if len(sub_pool) else np.array([], dtype=int))
        ax[1].scatter(cons[sub], ante[sub], s=6, alpha=0.3, color="#55A868")
        ax[1].axhline(0, color="k", lw=0.5); ax[1].axvline(0, color="k", lw=0.5)
        ax[1].set_xlabel("consequent Δlogit  (wᵀΔx)")
        ax[1].set_ylabel("antecedent Δlogit  (s·Δω, firing)")
        ax[1].set_title(f"antecedent share of |Δlogit| = {ante_frac:.2f}")

        # (c) SMOKING GUN: per-concept Stage-1 error vs β
        ax[2].scatter(beta_j, err_j * 100, s=14, alpha=0.6, color="#8172B3")
        ax[2].set_xlabel("per-concept β  (true-class, posterior-weighted)")
        ax[2].set_ylabel("Stage-1 error rate (%)")
        ax[2].set_title(f"error vs β   (r={r_err_beta:.2f}, ρ={rho_err_beta:.2f})")

        fig.tight_layout()
        fig.savefig(out_dir / "natural_noise_probe.png", dpi=130)
        print(f"Saved {out_dir / 'natural_noise_probe.png'}")
    except Exception as e:
        print(f"[plot skipped] {e}")

    # ── console summary ──────────────────────────────────────────────────────
    cs = summary["dcnfis_channel_split"]
    print("\n" + "=" * 60)
    print(f"GT→pred accuracy drop:  "
          f"dcnfis={summary['accuracy_gt_vs_pred']['dcnfis']['drop_pp']:.2f}pp  "
          f"linear={summary['accuracy_gt_vs_pred']['linear']['drop_pp']:.2f}pp")
    print(f"DCNFIS antecedent share of |Δlogit|:  overall={cs['antecedent_fraction_of_magnitude']:.2f}  "
          f"on flips={cs['antecedent_fraction_on_flips']:.2f}")
    print(f"rule-switch rate: {cs['rule_switch_rate']:.3f}  (on flips {cs['rule_switch_rate_on_flips']:.3f})")
    print(f"closed-form vs forward MAE: {cs['closed_form_vs_forward_mae']:.2e}")
    print(f"per-concept Stage-1 acc: mean={summary['stage1_accuracy_per_concept']['mean']:.1f}% "
          f"[{summary['stage1_accuracy_per_concept']['min']:.1f}, "
          f"{summary['stage1_accuracy_per_concept']['max']:.1f}]")
    print(f"corr(error_j, β_j): pearson={r_err_beta:.3f}  spearman={rho_err_beta:.3f}")
    print("=" * 60)
    print(f"Saved {out_dir / 'natural_noise_probe.json'}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Natural-noise firing-strength probe")
    p.add_argument("--stage1_ckpts", nargs="+", required=True,
                   help="Shared soft Stage-1, or one per seed")
    p.add_argument("--dcnfis_ckpts", nargs="+", required=True, help="one per seed")
    p.add_argument("--dcnfis_num_rules", type=int, default=1)
    p.add_argument("--linear_ckpts", nargs="+", required=True, help="one per seed")
    p.add_argument("--linear_kind", choices=["linear", "mlp"], default="linear")
    p.add_argument("--linear_hidden_dim", type=int, default=512)
    p.add_argument("--names_json",
                   default="data/instance_concepts/selected_attr_ids.json")
    p.add_argument("--data_dir", default="data/class_attr_data_10")
    p.add_argument("--image_root", default="data/CUB_200_2011")
    p.add_argument("--attributes_txt",
                   default="data/CUB_200_2011/attributes/attributes.txt")
    p.add_argument("--out_dir", default="outputs/exp11/natural_noise_probe")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
