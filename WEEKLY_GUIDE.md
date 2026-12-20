# TrustGO: Week-by-Week Guide

Each notebook builds on the previous week's results, so **run them in order: 01 → 02 → 03 → 04 → 05**.
Heavy results are cached in Google Drive under `MyDrive/TrustGO/cache/`. If Colab disconnects, run **Run all** again and the notebook resumes where it stopped.

Every notebook runs the same way:
1. Open Colab (https://colab.research.google.com) → File → Open notebook → GitHub tab → choose the notebook
2. If needed: Runtime → Change runtime type → **T4 GPU**
3. Runtime → **Run all** → allow Google Drive access when asked
4. At the end a zip downloads automatically; all files are also saved in `MyDrive/TrustGO/<week>/`
5. File → Save a copy in GitHub, to keep the notebook with its outputs in the repo

---

## Week 1: `01_week1_data_eda_go_dag.ipynb`
**Runtime:** CPU · **Time:** 15–20 min (first run downloads about 0.7 GB)

**What it does:** Builds the dataset from UniProtKB/Swiss-Prot, keeping only experimentally supported GO annotations. It then writes a provenance manifest (release, SHA-256), produces EDA plots, and builds the GO DAG parser with unit tests.

**Outputs:** `results/data_manifest.csv`, `week1_summary.json`, the top-100 terms for each of the three ontologies, and two plots.

**Afterwards:** copy `results/` and `figures/` to Drive, using the notebook's last cell or the snippet from the earlier guide.

---

## Week 2: `02_week2_splits_embeddings_baselines.ipynb`
**Runtime:** T4 GPU · **Time:** 1–2 h

**What it does:**
- Clusters proteins with MMseqs2 at 30% identity and splits them train/val/calib/test = 70/10/10/10
- Checks for homology leakage with DIAMOND
- Builds label spaces from the training data only (terms with ≥50 proteins)
- Computes ESM-2 35M embeddings
- Runs baselines: naive, DIAMOND top-hit and weighted, ESM-2 linear and MLP, each ± propagation
- Compares our Smith–Waterman implementation with DIAMOND

**Outputs (`week2/`):** `split_summary.csv`, `leakage_check.csv`, `label_space_summary.csv`, `baselines_split30.csv`, `table2_rows.tex` and three figures. Scores for every method are saved in `cache/scores/`; these are the inputs to Week 3.

**Optional (if time allows):** in the first cell, set `SPLITS_TO_RUN = [30, 50, 70]` and add `'esm2_t30_150M_UR50D'` to `EMBED_MODELS`, then run again. This is not required, because Week 4 computes anything missing.

---

## Week 3: `03_week3_conformal_deferral.ipynb`
**Runtime:** CPU is enough (a GPU only speeds up the deep-ensemble baseline) · **Time:** 20–60 min

**What it does:**
1. **Calibration:** temperature and Platt scaling, evaluated with ECE, Brier score and reliability diagrams.
2. **Max-propagation + conformal risk control,** both marginal and Mondrian (one threshold per identity bin). It reports whether the test FNR stays at or below the target α, how large the prediction sets are, and whether hierarchy violations are zero.
3. **Deferral:** compares TrustGO with random, max-probability, entropy, set-size, homology-only and deep-ensemble policies. Metrics are AURC and the share of errors caught at 5/10/20% review budgets.
4. **DeepGO-SE (optional):** place `MyDrive/TrustGO/external/deepgose_MFO.tsv` (columns: protein, term, score) and the notebook evaluates it in the same framework. For a fair comparison, DeepGO-SE must be retrained on our training split; follow the README of its official GitHub repository (linked from the DeepGO-SE paper).

**Outputs (`week3/`):** `calibration.csv`, `conformal.csv`, `risk_vs_alpha.csv`, `risk_by_identity.csv`, `deferral_policies.csv`, `latex_rows_week3.tex`, and four figures: reliability diagram, risk vs. α, risk by identity bin, and risk–coverage curves.

**What counts as an error:** a protein whose prediction set has F1 < 0.5 against its true terms. The per-protein risk is 1 − F1.

**What to show the supervisor:**
- The risk vs. α plot: the test FNR should follow or stay below the target line
- Whether Mondrian calibration keeps the risk under control for low-identity proteins
- Whether TrustGO's curve sits below the other policies in the risk–coverage plot

---

## Week 4: `04_week4_ablation_robustness.ipynb`
**Runtime:** T4 GPU · **Time:** 1–3 h (BP is the slowest)

**What it does:**
1. **Main results over 5 seeds** (30% split, ESM-2 35M MLP), reported as mean ± 95% CI
2. **Ablation:** removes max-propagation, conformal calibration, the homology signal, the uncertainty signal and Mondrian calibration, one at a time
3. **Statistical tests:** paired bootstrap of TrustGO against every other deferral policy, with Holm correction
4. **Robustness:** 30/50/70% splits × ESM-2 35M/150M × seeds. Anything missing is computed by the notebook.

**Outputs (`week4/`):** `main_mean_ci.csv`, `ablation.csv`, `stat_tests.csv`, `robustness_mean.csv`, `latex_rows_week4.tex`

**If short on time:** set `SEEDS = [42, 43, 44]` and `ROBUST_SEEDS = [42]` in the first cell.

**Also this week:** the course report and demo. Paste the lines from `latex_rows_week4.tex` into the paper's Table 2, ablation and robustness tables.

---

## Journal extension: `05_journal_temporal_prott5_cases.ipynb` (after the course)
**Runtime:** T4 GPU · **Time:** 1–3 h (two large downloads: the old release, about 0.5–0.7 GB, and ProtT5 embeddings, about 1.3 GB)

**What it does:**
1. **Temporal holdout:** trains on an older Swiss-Prot release (default `2024_01`) and tests on proteins that gained experimental annotations by the current release. NK = no annotation in any aspect before; LK = annotated in another aspect before. Calibration uses the old data, so this shows how well the guarantee holds under distribution shift.
2. **ProtT5 backbone:** uses UniProt's published per-protein embeddings (`per-protein.h5`), so no GPU is needed for it. It is compared with ESM-2 on the same proteins.
3. **Case studies:** examples of correct acceptance, correct deferral and failures, with UniProt links and GO term names, for the paper's case-study table.

**If the old release fails to download:** set `OLD_RELEASE` to another release, e.g. `'2023_01'`.

**Outputs (`journal/`):** `temporal_holdout.csv`, `backbones_prott5.csv`, `case_studies.csv`, `latex_rows_cases.tex`

---

## Tracker text

**Week 3 Progress**
> • Calibration of ESM-2 scores (temperature, Platt): ECE, Brier, reliability diagrams.
> • Max-propagation + conformal risk control (marginal and Mondrian by identity bin) on the calibration split; empirical FNR vs. target α, set size, 0% hierarchy violations.
> • Homology-aware deferral (conformal set size + DIAMOND identity, weight chosen on validation) compared with random, max-probability, entropy, set-size, homology-only and deep-ensemble policies: AURC and errors captured at 5/10/20% review budgets.
> • 9 new unit tests (28 total), including an empirical check of the conformal guarantee.

**Week 4 Progress**
> • Main results over 5 seeds (mean ± 95% CI); ablation of each component; paired bootstrap tests with Holm correction against all deferral baselines.
> • Robustness across 30/50/70% identity splits and ESM-2 35M/150M.
> • Course report, demo and paper draft v1 with final tables.

Keep only what was actually done, and add the key numbers, e.g. the MF empirical FNR at α = 0.10 and the share of errors caught at a 10% review budget.

---

## Checking the code
```bash
pip install numpy pandas scikit-learn pytest
python -m pytest -q tests      # 28 passed
```
