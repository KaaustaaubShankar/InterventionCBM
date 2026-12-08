# Repo Cleanup Implementation Plan

> **For agentic workers:** Verification-step plan (file moves + docs, not TDD code). Steps use checkbox (`- [ ]`) syntax.

**Goal:** Make InterventionCBM legible and credible to a recruiter, framed against the CBM paper, without changing how the research code runs.

**Architecture:** Physically move shell scripts + docs; keep `src/` flat; untrack dataset + heavy weights (no history rewrite); add README + requirements.txt. Land on `main` via PR.

**Tech Stack:** git, Python (existing venv), Markdown.

**Spec:** `docs/superpowers/specs/2026-12-08-repo-cleanup-design.md`

## Global Constraints

- No functional/behavioral change to Python code. `python src/<file>.py` from repo root must still work.
- No git history rewrite / force-push. Untrack only (files stay on disk).
- Do not discard the uncommitted change to `src/plot_tti_combined.py`.
- `src/` stays physically flat (flat sibling imports).
- README numbers must be real (pulled from `outputs/` summaries / `experiment_protocol.md`), never invented.

## Review Focus

- A moved `scripts/*.sh` still references `python src/...` (repo-root relative) — confirm paths unchanged, document "run from repo root".
- Untracking `data/`/weights must `git rm --cached` only — verify files still present on disk afterward.
- `.gitignore` must not accidentally ignore the kept lightweight `outputs/` artifacts (`.json/.csv/.png/.txt`).

---

### Task 1: Branch + preserve in-progress work

- [ ] Inspect `git diff src/plot_tti_combined.py`; decide keep (commit with cleanup) — do not discard.
- [ ] Create branch `chore/recruiter-cleanup` off `experiment-10`.
- [ ] Verify: `git status` shows the branch and the modified file intact.

### Task 2: Reorganize scripts and docs

- [ ] `git mv` all root `*.sh` → `scripts/`.
- [ ] `git mv` `experiment_protocol.md`, `joint_cbm_sigmoid_training_protocol.md`, `tti_implementation_prompt.md` → `docs/`.
- [ ] `git rm` empty `training_notes.md`.
- [ ] Verify: root no longer lists loose `.sh`/protocol `.md`; `grep "python src/" scripts/*.sh` still shows repo-root-relative calls (unchanged).
- [ ] Commit.

### Task 3: Untrack dataset + heavy weights, add data README

- [ ] `git rm -r --cached data`.
- [ ] `git rm --cached` all `outputs/**/*.pth` and `outputs/**/*.pt`.
- [ ] Update `.gitignore`: add `/data/`, `outputs/**/*.pth`, `outputs/**/*.pt` (keep venv, ConceptBottleneck entries).
- [ ] Create `data/README.md`: CUB-200-2011 download link + the preprocessing the project expects (from `docs/experiment_protocol.md`).
- [ ] Verify: `git status` shows deletions staged; `ls data/CUB_200_2011 | head` confirms files still on disk; kept `outputs/*.json/.png/.csv/.txt` still tracked.
- [ ] Commit.

### Task 4: requirements.txt

- [ ] `venv/bin/pip freeze` → `requirements.txt` (trim obviously-local/editable noise; keep torch, numpy, sklearn, matplotlib, etc.).
- [ ] Verify: file exists, lists core deps.
- [ ] Commit.

### Task 5: Gather real headline numbers

- [ ] Read `docs/experiment_protocol.md` results sections + scan `outputs/*/**summary*.json` / csv for: baseline concept acc, GT vs pred label acc + gap, ANFIS-vs-linear comparison, TTI accuracy-vs-#concepts.
- [ ] Record the 4–6 numbers to cite (no new file; feeds Task 6).

### Task 6: Write README.md

- [ ] Create root `README.md`: title + one-line pitch; CBM background (2 sentences + link to `readings/original_cbm.pdf`); **this project's contribution** (ANFIS/DCNFIS `c→y` + effect on TTI); **repo map** (table grouping `src/` scripts by role: data prep / models / training schemes / TTI / eval / plotting; plus `scripts/`, `docs/`, `outputs/`, `readings/`); **key results** (numbers from Task 5); **setup & run** (venv + requirements, get data via `data/README.md`, run one experiment).
- [ ] Verify: every script named in the table exists in `src/`; every number traces to a real source; links resolve.
- [ ] Commit.

### Task 7: Integrate

- [ ] Push `chore/recruiter-cleanup`.
- [ ] Open PR into `main` summarizing the cleanup.
- [ ] Report PR link; do not merge.

## Self-Review notes

- Spec coverage: scripts→scripts/ (T2), docs→docs/ (T2), untrack data/weights + data README (T3), requirements (T4), README w/ paper framing + repo map + results (T5/T6), land on main via PR (T7), preserve in-progress file (T1). All covered.
- Proportion: plan ≈ the work; no code transcribed.
