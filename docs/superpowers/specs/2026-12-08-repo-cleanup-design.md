# Design: Recruiter-facing cleanup of InterventionCBM

**Date:** 2026-12-08
**Status:** Awaiting approval

## Intent / why

The repo is a live research codebase ("ANFIS-CBM for Human-Centric Interpretable
Learning") that extends the Concept Bottleneck Models paper (Koh et al., 2020,
arXiv 2007.04612) by replacing the linear `c → y` label predictor with
ANFIS/DCNFIS neuro-fuzzy predictors and studying how that changes test-time
intervention (TTI).

Right now it reads like a working directory, not a portfolio piece: no README,
~25 cryptically-named shell scripts dumped at the root, protocol/notes `.md`
files scattered at the root, and the CUB dataset (11,796 images) plus model
checkpoints committed into the tree. **Goal:** make it legible and credible to a
recruiter skimming the GitHub page, framed so the code visibly maps onto the CBM
paper.

## Goals

- A strong `README.md` that explains, in the paper's vocabulary, what the project
  is, the ANFIS contribution on top of CBM, how the code maps to the paper
  (training schemes, concept caching, TTI), key results, and how to run it.
- A clean root: shell scripts grouped into `scripts/`, protocol docs into `docs/`.
- The file tree and GitHub page no longer show the raw dataset or heavy weights.
- A `requirements.txt` so the environment is reproducible.
- Everything lands on `main` via a PR (the branch a recruiter sees first).

## Non-goals

- No functional/behavioral changes to the research code. Runs must still work.
- No git *history* rewrite / force-push (chosen: untrack + document, not purge).
  History stays ~2.3 GB; the *tree* and GitHub view become clean.
- Not a curated figures/findings showcase (that was the declined "Full" option).

## Anti-goals (would make this a failure)

- Breaking imports or script invocation so the code no longer runs.
- Losing the user's uncommitted work (`src/plot_tti_combined.py` is modified) or
  deleting result artifacts they want kept.
- Deleting the actual dataset/checkpoints from the user's **disk** (only untrack
  from git).

## Constraints discovered

- **Flat sibling imports.** Every `src/*.py` does `from model import ...`,
  `from data import ...`, `from tti import ...`, etc., and all shell scripts call
  `python src/<file>.py` from the repo root. Moving `src/` files into subfolders
  would break all of this. So `src/` stays flat.
- Some shell scripts invoke `src/eval_tti.py`, `src/eval_targeted_tti.py`,
  `src/eval_noise_robustness.py`, `src/eval_confidence.py` which do **not** exist
  on this branch (`experiment-10`). Noted as loose ends; not fixed here.
- `main` is 40 commits behind `experiment-10` and has messy commit messages.
  The cleanup work will be based on current `experiment-10` state.

## Approaches considered

1. **Full physical reorg (move `src/` into subpackages + `scripts/`).** Cleanest
   tree, but the flat imports and `python src/x.py` calls make it a large, risky
   refactor on code that can't be run/verified here (data untracked, heavy).
   Rejected: high risk of silently breaking runs, low recruiter payoff.
2. **Light touch (README + .gitignore only).** Lowest risk, but the root stays
   cluttered with `exp*.sh`. Rejected by user (chose Standard).
3. **Standard: document-organize `src/`, physically move scripts + docs, untrack
   data/weights, add README + requirements.** *(Chosen.)* Gets the recruiter-
   facing payoff (clean tree, clear README, reproducible) without touching how
   the Python runs. `src/` is "organized" via a README table grouping scripts by
   role, not by moving files.

## The plan (what gets built)

**File moves (git mv, preserves history):**
- `*.sh` at root → `scripts/`. (They call `python src/...` relative to repo root,
  so they still run when invoked from root; README documents that.)
- `experiment_protocol.md`, `joint_cbm_sigmoid_training_protocol.md`,
  `tti_implementation_prompt.md` → `docs/`.
- Delete empty `training_notes.md`.

**Untracking (data stays on disk, removed from git index + ignored):**
- `data/` → untrack, add to `.gitignore`, add `data/README.md` with CUB download
  + preprocessing instructions (from the paper / `experiment_protocol.md`).
- In `outputs/`: untrack heavy weights/caches (`*.pth`, `*.pt`) via `.gitignore`;
  **keep** lightweight result artifacts (`*.json`, `*.csv`, `*.txt`, `*.png`,
  `*.npz`, `*.md`) so results stay visible as evidence.

**New files:**
- `README.md` at root — sections: title + one-line pitch; background (CBM in two
  sentences, with a link to the paper in `readings/`); **this project's
  contribution** (ANFIS/DCNFIS label predictor + its effect on TTI); **repo map**
  (table: `src/` scripts grouped by role — data prep, models, training schemes,
  TTI, eval, plotting — and what `scripts/`, `docs/`, `outputs/`, `readings/`
  hold); **key results** (headline numbers pulled from `experiment_protocol.md` /
  `outputs/*/summary` — baseline gap, ANFIS vs linear, TTI curves); **setup &
  run** (venv + requirements, get data, run an experiment).
- `requirements.txt` — generated from the existing `venv` (pip freeze, trimmed).

**Integration:**
- Do the work on a cleanup branch off `experiment-10`, open a PR into `main`.
  Preserve the modified `src/plot_tti_combined.py` (inspect the diff first; keep
  or commit the user's change, don't discard it).

## Left to the builder

- Exact grouping/wording of the `src/` table and which headline numbers to
  surface in README "key results" (pull real numbers from `outputs/` summaries).
- Whether to keep or trim individual result files if `outputs/` still looks noisy
  after dropping weights.
- requirements.txt pinning granularity.
