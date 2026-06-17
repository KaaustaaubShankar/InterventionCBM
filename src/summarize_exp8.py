"""
summarize_exp8.py — Collect Experiment 8 results into one table + bar chart.

Reads outputs/experiment_8/seed_<seed>_<tag>/result.json for every head that has
been trained and writes:
    outputs/experiment_8/summary.json
    outputs/experiment_8/summary.png   (val vs test accuracy, per head)

Exp 8 trains the three C→Y heads but on a 22-concept subset (7
interpretable attribute groups) of the class-level GT concept vectors.
This is to test whether a smaller number of concepts (and thus fewer parameters) can help the C→Y heads (mostly the ANFIS and DCNFIS) to generalize better and close the gap to the linear head.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HEAD_ORDER = ["linear", "anfis", "dcnfis"]


def collect(exp_dir: Path) -> list[dict]:
    rows = []
    for result_path in sorted(exp_dir.glob("seed_*/result.json")):
        with open(result_path) as f:
            rows.append(json.load(f))
    return rows


def head_key(row: dict) -> int:
    return HEAD_ORDER.index(row["classifier"]) if row["classifier"] in HEAD_ORDER else 99


def main() -> None:
    p = argparse.ArgumentParser(description="Summarize Experiment 8 results")
    p.add_argument("--exp_dir", default="outputs/experiment_8")
    args = p.parse_args()
    exp_dir = Path(args.exp_dir)

    rows = collect(exp_dir)
    if not rows:
        print(f"No result.json files found under {exp_dir} — train some heads first.")
        return

    rows.sort(key=head_key)

    n_concepts = rows[0].get("n_concepts", "?")

    # ── Table ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"Experiment 8 — C→Y heads on {n_concepts}-concept class subset")
    print(f"{'Head':<14}{'Params':>10}{'Val acc':>11}{'Test acc':>11}")
    print("-" * 60)
    for r in rows:
        print(f"{r['tag']:<14}{r['n_params']:>10,}"
              f"{r['best_val_acc']:>10.2f}%{r['test_acc']:>10.2f}%")
    print("=" * 60)

    with open(exp_dir / "summary.json", "w") as f:
        json.dump(rows, f, indent=2)
    print(f"Saved {exp_dir / 'summary.json'}")

    # ── Grouped bar chart (val vs test acc, per head) ─────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        heads = [h for h in HEAD_ORDER
                 if any(r["classifier"] == h for r in rows)]
        x = np.arange(len(heads))
        w = 0.38

        def acc_for(head, field):
            for r in rows:
                if r["classifier"] == head:
                    return r[field]
            return 0.0

        fig, ax = plt.subplots(figsize=(8, 4.8))
        val_acc = [acc_for(h, "best_val_acc") for h in heads]
        test_acc = [acc_for(h, "test_acc") for h in heads]

        b1 = ax.bar(x - w / 2, val_acc, w, label="val", color="#3a7ebf")
        b2 = ax.bar(x + w / 2, test_acc, w, label="test", color="#e07b39")
        for bars in (b1, b2):
            for rect in bars:
                h = rect.get_height()
                ax.text(rect.get_x() + rect.get_width() / 2, h + 0.4,
                        f"{h:.1f}", ha="center", va="bottom", fontsize=9)

        ax.set_xticks(x)
        ax.set_xticklabels([h.upper() for h in heads], fontsize=11)
        ax.set_ylabel("Accuracy (%)", fontsize=11)
        ax.set_title(f"Exp 8 — C→Y heads on {n_concepts}-concept GT class subset",
                     fontsize=12, fontweight="bold")
        ax.legend(fontsize=10)
        top = max(val_acc + test_acc + [1.0])
        ax.set_ylim(0, top * 1.12)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        fig.tight_layout()
        fig.savefig(exp_dir / "summary.png", dpi=150, bbox_inches="tight")
        print(f"Saved {exp_dir / 'summary.png'}")
    except ImportError:
        print("matplotlib not found — skipping plot")


if __name__ == "__main__":
    main()
