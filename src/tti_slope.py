"""
tti_slope.py — Experiment 10.4 slope metric (the headline comparison).

The TTI curve traces top-1 accuracy as 0..7 attribute groups are revealed. Its
*slope* — accuracy gained per group revealed — measures how efficiently a head
turns human corrections into accuracy. Exp 10's claim is that training on graded
annotator UNCERTAINTY steepens the fuzzy heads (ANFIS / DCNFIS) relative to both
the linear head and to their own Exp 9.4 (hard-trained) baseline.

For every (policy, head) this reads the per-seed tti_results.json written by
tti_cy_subset.py (laid out by tti_exp10.sh / tti_exp9.sh as
``<tti_dir>/<policy>/<run_prefix>_seed<seed>/tti_results.json``) and reports two
slope summaries of the seed-averaged max curve:

  mean_step  — mean per-group accuracy gain = (acc[7] - acc[0]) / 7
               (the average step delta over n = 0 -> 7)
  fit_slope  — least-squares slope of accuracy vs groups-revealed over n = 0..7

both seed-averaged (mean ± std across seeds). It then prints a table comparing the
Exp 10 (uncertainty-trained) heads against their Exp 9.4 (hard-trained)
counterparts, and — under the ``oracle`` policy — a verdict on the success
criterion:

  ANFIS / DCNFIS slope  >  linear slope (same scale, Exp 10)   AND
  ANFIS / DCNFIS slope  >  its own Exp 9.4 slope (same head)

Usage:
    python src/tti_slope.py --exp10_tti outputs/exp10/tti --exp9_tti outputs/exp9/tti \\
        --out outputs/exp10/plots/slope_table.json
    # Exp 10 only (no hard-trained baseline yet):
    python src/tti_slope.py --exp10_tti outputs/exp10/tti
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

KNOWN_POLICIES = ["abstain", "zero", "oracle"]
SCALES = ["small", "large"]
MODELS = ["linear", "anfis", "dcnfis"]
MODEL_LABEL = {"linear": "Linear", "anfis": "ANFIS", "dcnfis": "DCNFIS"}


# ─────────────────────────────────────────────────────────────────────────────
# Run-prefix layout (matches plot_tti.py PAIRS / tti_exp{9,10}.sh)
# ─────────────────────────────────────────────────────────────────────────────

def run_prefixes(rules_small: int, rules_large: int, hidden: int) -> dict[str, dict[str, str]]:
    return {
        "small": {
            "linear": "small_linear",
            "anfis":  f"small_anfis_r{rules_small}",
            "dcnfis": f"small_dcnfis_r{rules_small}",
        },
        "large": {
            "linear": f"large_linear_h{hidden}",
            "anfis":  f"large_anfis_r{rules_large}",
            "dcnfis": f"large_dcnfis_r{rules_large}",
        },
    }


def detect_policies(tti_dir: Path) -> list[str]:
    found = [p for p in KNOWN_POLICIES if (tti_dir / p).is_dir()]
    return found if found else []


# ─────────────────────────────────────────────────────────────────────────────
# Slope computation
# ─────────────────────────────────────────────────────────────────────────────

def load_curve(tti_dir: Path, policy: str, run_prefix: str, seed: int):
    """Return (n_replace, avg_max_curve) for one seed, or None."""
    p = tti_dir / policy / f"{run_prefix}_seed{seed}" / "tti_results.json"
    if not p.exists():
        return None
    data = json.loads(p.read_text())
    return np.asarray(data["n_replace"], float), np.asarray(data["avg_max_curve"], float)


def curve_slopes(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(mean per-group gain, least-squares fitted slope) for one curve."""
    mean_step = float((y[-1] - y[0]) / (x[-1] - x[0])) if x[-1] != x[0] else 0.0
    fit_slope = float(np.polyfit(x, y, 1)[0])
    return mean_step, fit_slope


def head_slopes(tti_dir: Path, policy: str, run_prefix: str,
                seeds: list[int]) -> dict | None:
    """Seed-averaged slopes for one head, or None if no seed files were found."""
    mean_steps, fit_slopes, base, ceil = [], [], [], []
    n_seeds = 0
    for s in seeds:
        res = load_curve(tti_dir, policy, run_prefix, s)
        if res is None:
            continue
        x, y = res
        ms, fs = curve_slopes(x, y)
        mean_steps.append(ms); fit_slopes.append(fs)
        base.append(float(y[0])); ceil.append(float(y[-1]))
        n_seeds += 1
    if n_seeds == 0:
        return None
    return {
        "run_prefix": run_prefix,
        "n_seeds": n_seeds,
        "mean_step": float(np.mean(mean_steps)),
        "mean_step_std": float(np.std(mean_steps)),
        "fit_slope": float(np.mean(fit_slopes)),
        "fit_slope_std": float(np.std(fit_slopes)),
        "acc_n0": float(np.mean(base)),
        "acc_n7": float(np.mean(ceil)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────────────────────────────────────

def gather(tti_dir: Path | None, policy: str, prefixes, seeds) -> dict:
    """{scale: {model: head_slopes|None}} for one policy, or empty if dir missing."""
    out: dict[str, dict[str, dict | None]] = {}
    if tti_dir is None:
        return out
    for scale in SCALES:
        out[scale] = {}
        for model in MODELS:
            out[scale][model] = head_slopes(tti_dir, policy, prefixes[scale][model], seeds)
    return out


def fmt(v: float | None, std: float | None = None) -> str:
    if v is None:
        return "   —   "
    return f"{v:+.3f}±{std:.3f}" if std is not None else f"{v:+.3f}"


def print_policy_table(policy: str, exp10: dict, exp9: dict) -> None:
    print("\n" + "=" * 86)
    print(f"Policy: {policy}    (slope = accuracy gained per group revealed, n=0->7)")
    print("-" * 86)
    print(f"{'head':<22}{'Exp10 mean_step':>20}{'Exp9 mean_step':>18}{'Δ(10-9)':>12}{'fit10':>14}")
    print("-" * 86)
    for scale in SCALES:
        for model in MODELS:
            h10 = exp10.get(scale, {}).get(model)
            h9 = exp9.get(scale, {}).get(model)
            name = f"{scale}/{MODEL_LABEL[model]}"
            if h10 is None and h9 is None:
                continue
            s10 = fmt(h10["mean_step"], h10["mean_step_std"]) if h10 else "   —   "
            s9 = fmt(h9["mean_step"], h9["mean_step_std"]) if h9 else "   —   "
            if h10 and h9:
                delta = fmt(h10["mean_step"] - h9["mean_step"])
            else:
                delta = "   —   "
            f10 = fmt(h10["fit_slope"]) if h10 else "   —   "
            print(f"{name:<22}{s10:>20}{s9:>18}{delta:>12}{f10:>14}")
    print("=" * 86)


def verdict(exp10: dict, exp9: dict) -> dict:
    """Success criterion under oracle: fuzzy slope > linear (Exp10) AND > Exp9 self."""
    rows = []
    for scale in SCALES:
        lin = exp10.get(scale, {}).get("linear")
        for model in ("anfis", "dcnfis"):
            h10 = exp10.get(scale, {}).get(model)
            h9 = exp9.get(scale, {}).get(model)
            if h10 is None:
                continue
            beats_linear = (lin is not None) and (h10["mean_step"] > lin["mean_step"])
            beats_exp9 = (h9 is not None) and (h10["mean_step"] > h9["mean_step"])
            rows.append({
                "head": f"{scale}/{MODEL_LABEL[model]}",
                "scale": scale, "model": model,
                "slope_exp10": h10["mean_step"],
                "slope_linear_exp10": (lin["mean_step"] if lin else None),
                "slope_exp9": (h9["mean_step"] if h9 else None),
                "beats_linear": bool(beats_linear),
                "beats_exp9": (None if h9 is None else bool(beats_exp9)),
                "pass": bool(beats_linear and (h9 is None or beats_exp9)),
            })
    return {"rows": rows}


def print_verdict(v: dict, have_exp9: bool) -> None:
    print("\n" + "#" * 86)
    print("SUCCESS CRITERION (oracle): fuzzy slope > linear slope (Exp10)"
          + (" AND > its Exp 9.4 slope" if have_exp9 else "  [Exp 9.4 baseline absent]"))
    print("-" * 86)
    for r in v["rows"]:
        vs_lin = "✓" if r["beats_linear"] else "✗"
        if r["beats_exp9"] is None:
            vs9 = "—"
        else:
            vs9 = "✓" if r["beats_exp9"] else "✗"
        tag = "PASS" if r["pass"] else "FAIL"
        print(f"  {r['head']:<16}  slope={r['slope_exp10']:+.3f}  "
              f">linear:{vs_lin}  >Exp9:{vs9}   -> {tag}")
    print("#" * 86)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="Exp 10.4 TTI slope metric + Exp 9.4 comparison")
    p.add_argument("--exp10_tti", required=True,
                   help="Exp 10 TTI dir (policy subfolders), e.g. outputs/exp10/tti")
    p.add_argument("--exp9_tti", default=None,
                   help="Exp 9.4 (hard-trained) TTI dir for the slope baseline. Optional.")
    p.add_argument("--policies", nargs="*", default=None,
                   help="Policies to report (default: auto-detect from exp10_tti)")
    p.add_argument("--seeds", nargs="*", type=int, default=[1, 2, 3])
    p.add_argument("--rules_small", type=int, default=1)
    p.add_argument("--rules_large", type=int, default=4)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--out", default=None, help="Write the slope table JSON here.")
    args = p.parse_args()

    exp10_dir = Path(args.exp10_tti)
    exp9_dir = Path(args.exp9_tti) if args.exp9_tti else None
    prefixes = run_prefixes(args.rules_small, args.rules_large, args.hidden)

    policies = args.policies or detect_policies(exp10_dir)
    if not policies:
        raise SystemExit(f"No policy subfolders found under {exp10_dir} "
                         f"(expected one of {KNOWN_POLICIES}).")
    print(f"Policies: {policies}   seeds: {args.seeds}")
    print(f"Exp 10 TTI: {exp10_dir}")
    print(f"Exp 9.4 TTI: {exp9_dir if exp9_dir else '(none — Exp 10 slopes only)'}")

    summary: dict = {"policies": {}, "seeds": args.seeds,
                     "exp10_tti": str(exp10_dir),
                     "exp9_tti": (str(exp9_dir) if exp9_dir else None)}

    for policy in policies:
        exp10 = gather(exp10_dir, policy, prefixes, args.seeds)
        exp9 = gather(exp9_dir, policy, prefixes, args.seeds)
        print_policy_table(policy, exp10, exp9)
        entry = {"exp10": exp10, "exp9": exp9}
        if policy == "oracle":
            v = verdict(exp10, exp9)
            print_verdict(v, have_exp9=bool(exp9_dir))
            entry["verdict"] = v
        summary["policies"][policy] = entry

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2))
        print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
