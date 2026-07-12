"""
plot_firing_probe.py — Figure for the paired abstain-vs-zero firing probe.

Reads the JSON that tti_firing_probe.py already wrote (no model / torch needed)
and renders a 4-panel figure:

    (a) accuracy vs groups revealed — abstain (solid) vs zero (dashed),
        DCNFIS vs linear.  The phenomenon: DCNFIS's zero curve falls away.
    (b) abstain − zero accuracy gap vs n — the ~6x divergence.
    (c) firing vs additive channel — |mean antecedent| vs |mean consequent|
        (the 96% dominance), OR the antecedent-vs-penalty scatter if the
        per-image arrays (firing_probe_arrays.npz) are present.
    (d) top-15 concepts by mean antecedent firing damage when zeroed.

Usage:
    python src/plot_firing_probe.py --probe_dir outputs/exp11/firing_probe
    python src/plot_firing_probe.py --probe_dir outputs/exp11/small_firing_probe \\
        --out outputs/exp11/small_firing_probe/firing_probe.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = {"dcnfis": "#1D9E75", "linear": "#4C72B0"}   # model colour
NAME = {"dcnfis": "DCNFIS", "linear": "Linear"}


def tag(cfg: dict) -> str:
    """Human label for the head configuration."""
    k = cfg.get("dcnfis_num_rules")
    lk = cfg.get("linear_kind")
    size = "large" if (k and k > 1) or lk == "mlp" else "small"
    lin = f"linear h={cfg.get('linear_hidden_dim')}" if lk == "mlp" else "linear"
    return f"{size}: DCNFIS k={k} vs {lin}"


def main(a: argparse.Namespace) -> None:
    d = Path(a.probe_dir)
    S = json.loads((d / "firing_probe.json").read_text())
    dmg = json.loads((d / "concept_damage.json").read_text())
    cfg = S["config"]
    n = np.asarray(S["n_replace_axis"])
    acc = S["accuracy"]
    gap = S["abstain_minus_zero_gap"]
    cs = S["dcnfis_channel_split"]
    n_at = cfg["n_replace_attribution"]
    i_at = list(n).index(n_at)

    npz_path = d / "firing_probe_arrays.npz"
    have_scatter = npz_path.exists()

    fig, ax = plt.subplots(2, 2, figsize=(13, 9))

    # (a) accuracy curves ----------------------------------------------------
    for m in ("dcnfis", "linear"):
        ax[0, 0].plot(n, acc[m]["abstain"], color=COL[m], lw=2,
                      label=f"{NAME[m]} · abstain")
        ax[0, 0].plot(n, acc[m]["zero"], color=COL[m], lw=2, ls="--",
                      label=f"{NAME[m]} · zero")
    ax[0, 0].axvline(n_at, color="0.6", lw=1, ls=":")
    ax[0, 0].set_xlabel("groups revealed (n)")
    ax[0, 0].set_ylabel("top-1 accuracy (%)")
    ax[0, 0].set_title("(a) accuracy: abstain (solid) vs zero (dashed)")
    ax[0, 0].legend(fontsize=8, loc="lower right")
    ax[0, 0].grid(alpha=0.25)

    # (b) gap vs n -----------------------------------------------------------
    for m in ("dcnfis", "linear"):
        ax[0, 1].plot(n, gap[m], color=COL[m], lw=2.2, marker="o", ms=3,
                      label=NAME[m])
    g_dc, g_lin = gap["dcnfis"][i_at], gap["linear"][i_at]
    ratio = g_dc / g_lin if g_lin else float("nan")
    ax[0, 1].annotate(f"@n={n_at}:  {g_dc:.1f} vs {g_lin:.1f} pp  (≈{ratio:.0f}×)",
                      xy=(n_at, g_dc), xytext=(0.05, 0.9),
                      textcoords="axes fraction", fontsize=9,
                      arrowprops=dict(arrowstyle="->", color="0.5"))
    ax[0, 1].set_xlabel("groups revealed (n)")
    ax[0, 1].set_ylabel("abstain − zero  accuracy gap (pp)")
    ax[0, 1].set_title("(b) accuracy lost to zeroing")
    ax[0, 1].legend(fontsize=9)
    ax[0, 1].grid(alpha=0.25)

    # (c) channel split or scatter ------------------------------------------
    if have_scatter:
        z = np.load(npz_path)
        ante, pen = z["ante"], z["penalty"]
        sub = np.random.default_rng(0).choice(
            len(ante), size=min(3000, len(ante)), replace=False)
        ax[1, 0].scatter(pen[sub], ante[sub], s=6, alpha=0.3, color=COL["dcnfis"])
        ax[1, 0].set_xlabel(r"$\sum_{j\in Z}\, s\cdot\frac{1}{2}\beta\mu^2$  (penalty proxy)")
        ax[1, 0].set_ylabel("antecedent Δlogit (firing)")
        ax[1, 0].set_title(f"(c) firing drop vs penalty  "
                           f"(r={cs['corr_penalty_vs_antecedent']:.2f})")
        ax[1, 0].grid(alpha=0.25)
    else:
        mags = [abs(cs["mean_antecedent"]), abs(cs["mean_consequent"])]
        bars = ax[1, 0].bar(["antecedent\n(firing)", "consequent\n(additive)"],
                            mags, color=[COL["dcnfis"], "#B4B2A9"], width=0.6)
        for b, v in zip(bars, mags):
            ax[1, 0].text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}",
                          ha="center", va="bottom", fontsize=10)
        ax[1, 0].set_ylabel("|mean Δlogit contribution|")
        frac = cs["antecedent_fraction_of_magnitude"] * 100
        ax[1, 0].set_title(f"(c) DCNFIS channel split — firing = {frac:.0f}% of drop\n"
                           f"corr(½βμ², firing) = {cs['corr_penalty_vs_antecedent']:.2f}")

    # (d) top-15 concept damage ---------------------------------------------
    top = [r for r in dmg if r["times_zeroed"] > 0][:15]
    vals = [r["mean_antecedent_damage"] for r in top]
    labs = [(r["name"] or str(r["concept"])) for r in top]
    y = np.arange(len(top))
    ax[1, 1].barh(y, vals, color=COL["dcnfis"])
    ax[1, 1].set_yticks(y)
    ax[1, 1].set_yticklabels(labs, fontsize=7)
    ax[1, 1].invert_yaxis()
    ax[1, 1].set_xlabel("mean antecedent damage when zeroed")
    ax[1, 1].set_title("(d) top-15 concepts by firing damage")
    ax[1, 1].grid(axis="x", alpha=0.25)

    da = acc["dcnfis"]["abstain"][i_at] - acc["dcnfis"]["zero"][i_at]
    la = acc["linear"]["abstain"][i_at] - acc["linear"]["zero"][i_at]
    fig.suptitle(f"Paired abstain-vs-zero firing probe — {tag(cfg)}   "
                 f"(Exp 11 · {cfg.get('seeds')} seeds · n={n_at})\n"
                 f"Δacc: DCNFIS −{da:.1f}pp vs Linear −{la:.1f}pp   ·   "
                 f"firing = {cs['antecedent_fraction_of_magnitude']*100:.0f}% of DCNFIS logit drop   ·   "
                 f"split MAE {cs['closed_form_vs_forward_mae']:.0e}",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    out = Path(a.out) if a.out else d / "firing_probe.png"
    fig.savefig(out, dpi=140)
    print(f"Saved {out}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--probe_dir", required=True,
                   help="Directory containing firing_probe.json + concept_damage.json")
    p.add_argument("--out", default=None, help="Output PNG (default <probe_dir>/firing_probe.png)")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
