# TrustGO

**Ontology-Consistent Conformal Prediction and Risk-Controlled Deferral for Trustworthy Protein Function Annotation**

CSE526 Bioinformatics Algorithms (Fall 2026), Department of Computer Science and Engineering,
East West University, Dhaka — Group 2.
Supervisor: Hasan Mahmud, Islamic University of Technology (IUT), Gazipur.
Target: journal publication (to be decided with the supervisor).

## Research question
Do Gene Ontology (GO) hierarchy consistency and homology-aware uncertainty identify the proteins that need expert review better than model confidence alone, without hiding uncertain predictions?

## Findings

Two of our three claims held; the third did not. The paper reports this openly.

| Claim | Outcome |
|---|---|
| Ontology consistency | **Holds.** Max-propagation removes hierarchy violations affecting 32.4 / 68.7 / 30.2% of MF / BP / CC predictions, and slightly improves Fmax. |
| Conformal risk control | **Holds.** Empirical FNR 0.092–0.101 against a 0.10 target, and it survives a two-year temporal shift for 8 of 9 aspect/subgroup combinations. |
| Identity-stratified (Mondrian) calibration | **Holds, and is necessary.** Marginal calibration misses the target for remote proteins (MF <30% identity: 0.132); per-bin calibration brings it to 0.100. |
| Homology-aware deferral | **Does not hold.** Against conformal set size alone, the combined score gains 0.0000 captured@10% in MF (p = 1.00) and −0.0002 in CC (p = 0.74). Removing the homology term entirely changes nothing. |

In short: sequence identity earns its place in the *calibration*, not in the *deferral score*.

## Group members

Group 2, CSE526 — Bioinformatics Algorithms, Fall 2026.
Contributions follow the [CRediT](https://credit.niso.org/) taxonomy.

- **Abu Shahed Shah Md Nazmul Arefin** — Conceptualization; Methodology; Software (ESM-2 embeddings, classifier head, GO DAG traversal and ancestor propagation); Writing – original draft; Project administration
- **Md. Atik Ahammed** — Investigation; Data curation (dataset collection and preprocessing); Software (Smith–Waterman implementation, homology-clustered splits and leakage verification); Visualization; Writing – review & editing
- **Hasan Zahirul** — Investigation; Software (evaluation metrics); Formal analysis; Validation; Writing – review & editing
- **Yeamin Islam** — Software; Investigation (experiment runs); Visualization; Writing – review & editing
- **Nur Uddin Bhuiyan Rafi** — Investigation; Visualization; Writing – review & editing
- **Hasan Mahmud** — Supervision

## Data sources

Raw data is not redistributed here. `results/data_manifest.csv` lists every file with its
SHA-256 checksum, source URL and access date, so the exact dataset can be rebuilt.

| Resource | Release | Source |
|---|---|---|
| UniProtKB/Swiss-Prot | 2026_04 (04-Nov-2026) | [current_release](https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/) |
| UniProtKB/Swiss-Prot (temporal holdout) | 2024_01 | [previous_releases](https://ftp.uniprot.org/pub/databases/uniprot/previous_releases/) |
| Gene Ontology `go-basic.obo` | 2026-07-26 | [geneontology.org](https://geneontology.org/docs/download-ontology/) |

Both resources are distributed under CC BY 4.0.

## Pipeline
0. **Data**: Swiss-Prot experimental GO annotations, homology-clustered and temporal splits
1. **Predict**: ESM-2 embeddings → multilabel GO classifier (MF, BP, CC)
2. **Check**: GO-DAG ancestor-consistency enforcement, valid/obsolete ID checks
3. **Calibrate**: temperature/Platt scaling, conformal risk control (fit on calibration split only)
4. **Defer**: rank proteins for expert review by conformal set size under a fixed review budget. Sequence identity (Smith–Waterman / DIAMOND to the nearest labelled protein) enters as the grouping variable for calibration; adding it to the deferral score was tested and gave no gain (see Findings)
5. **Evaluate**: Fmax, hierarchical P/R, invalid-term rate, ECE/Brier, risk–coverage AUC, review efficiency; homology-clustered (30/50/70%) and temporal splits; 5 seeds, bootstrap CIs

## Repository layout
```
notebooks/
  01_week1_data_eda_go_dag.ipynb              Week 1: Swiss-Prot dataset, provenance manifest, EDA, GO DAG parser
  02_week2_splits_embeddings_baselines.ipynb  Week 2: MMseqs2 splits, DIAMOND leakage check, ESM-2 embeddings,
                                              baselines, evaluation, Smith-Waterman validation
  03_week3_conformal_deferral.ipynb           Week 3: calibration, max-propagation + conformal risk control
                                              (marginal / Mondrian), homology-aware deferral vs. other policies
  04_week4_ablation_robustness.ipynb          Week 4: 5-seed results, ablations, paired bootstrap tests (Holm),
                                              robustness over 30/50/70 % splits and ESM-2 35M/150M
  05_journal_temporal_prott5_cases.ipynb      Journal: temporal holdout (NK/LK), ProtT5 backbone, case studies
src/trustgo/    data, go_dag, metrics, splits, baselines, classifier, smith_waterman, embed,
                calibration, conformal, deferral, stats, temporal, pipeline
tests/          pytest unit tests (28)  ->  python -m pytest -q tests
paper/          LaTeX source (mirrors Overleaf)
WEEKLY_GUIDE.md step-by-step guide per week (English; WEEKLY_GUIDE_bn.md = Bangla)
data/ results/ figures/   local folders (data is never committed)
```
All notebooks cache heavy results in `MyDrive/TrustGO/cache/` and write outputs to `MyDrive/TrustGO/<week>/`.

## Reproducibility
- Seed: 42 (plus 4 more seeds for final experiments)
- Data: UniProtKB/Swiss-Prot reviewed proteins with experimental GO evidence (EXP, IDA, IPI, IMP, IGI, IEP, TAS, IC + HTP codes), built by the notebook from the UniProt flat file; release, SHA-256 and access date in `results/data_manifest.csv`. CAFA 6 (Kaggle) supported as an optional source.
- GO: `go-basic.obo` (release printed in the notebook); pin both releases for the final paper
- Temporal holdout (journal extension): train on an older Swiss-Prot release, test on experimental annotations added in a newer one
- Environment: `requirements.txt`. Versions used for the reported results:

| Component | Version |
|---|---|
| Python | 3.13.18 |
| PyTorch | 2.14.1 (CUDA 13.0) |
| NumPy | 2.4.6 |
| pandas | 2.2.3 |
| scikit-learn | 1.6.1 |
| matplotlib | 3.10.0 |
| fair-esm (ESM-2) | 2.0.0 |
| MMseqs2 | commit `32b48e93` (downloaded by the notebook) |
| DIAMOND | 2.2.9 (downloaded by the notebook) |

  Hardware: Google Colab, 2 CPU cores, NVIDIA Tesla T4 (16 GB). Per-stage times are in the paper.

## Status
- [x] Week 1: topic, data provenance, EDA, GO DAG parser with unit tests
- [x] Week 2: homology-clustered splits, leakage check, ESM-2 embeddings, DIAMOND + ESM-2 baselines, metrics, Smith–Waterman
- [x] Week 3: calibration, conformal risk control (marginal + Mondrian), deferral policies, optional DeepGO-SE
- [x] Week 4: multi-seed results, ablations, statistical tests, robustness; course report and demo
- [x] Journal extension: temporal holdout, ProtT5 backbone, case studies
- [ ] Zenodo release (DOI for the archived code and results)
