# TrustGO (working name)

**Ontology-Consistent Conformal Prediction and Homology-Aware Deferral for Trustworthy Protein Function Annotation**

CSE 526 Bioinformatics Algorithms (Fall 2026), IUT — Group 2. Supervisor: Prof. Dr. Hasan Mahmud.
Target: journal publication (to be decided with the supervisor).

## Research question
Do Gene Ontology (GO) hierarchy consistency and homology-aware uncertainty identify the proteins that need expert review better than model confidence alone, without hiding uncertain predictions?

## Pipeline
0. **Data**: Swiss-Prot experimental GO annotations, homology-clustered and temporal splits
1. **Predict**: ESM-2 embeddings → multilabel GO classifier (MF, BP, CC)
2. **Check**: GO-DAG ancestor-consistency enforcement, valid/obsolete ID checks
3. **Calibrate**: temperature/Platt scaling, conformal risk control (fit on calibration split only)
4. **Defer**: review policy combining uncertainty with homology (Smith–Waterman / DIAMOND identity to the nearest labelled protein) under a fixed review budget
5. **Evaluate**: Fmax, hierarchical P/R, invalid-term rate, ECE/Brier, risk–coverage AUC, review efficiency; homology-clustered (30/50/70%) and temporal splits; 5 seeds, bootstrap CIs

## Repository layout
```
notebooks/01_week1_data_eda_go_dag.ipynb              data download, provenance manifest, EDA, GO DAG parser
notebooks/02_week2_splits_embeddings_baselines.ipynb  MMseqs2 splits, DIAMOND leakage check, ESM-2 embeddings,
                                                      baselines, evaluation, Smith-Waterman validation
src/trustgo/   reusable, unit-tested code (data, go_dag, metrics, splits, baselines, classifier,
               smith_waterman, embed)
tests/         pytest unit tests  ->  run: python -m pytest -q tests
data/       raw data (NOT committed; see results/data_manifest.csv)
results/    manifests, tables, JSON summaries
figures/    plots for the paper
paper/      LaTeX source (mirrors Overleaf)
```

## Reproducibility
- Seed: 42 (plus 4 more seeds for final experiments)
- Data: UniProtKB/Swiss-Prot reviewed proteins with experimental GO evidence (EXP, IDA, IPI, IMP, IGI, IEP, TAS, IC + HTP codes), built by the notebook from the UniProt flat file; release, SHA-256 and access date in `results/data_manifest.csv`. CAFA 6 (Kaggle) supported as an optional source.
- GO: `go-basic.obo` (release printed in the notebook); pin both releases for the final paper
- Temporal holdout (journal extension): train on an older Swiss-Prot release, test on experimental annotations added in a newer one
- Environment: `requirements.txt`; GPU/time per experiment reported in the paper

## Status
- [x] Week 1: topic, data provenance, EDA, GO DAG parser with unit tests
- [x] Week 2: homology-clustered splits, leakage check, ESM-2 embeddings, DIAMOND + ESM-2 baselines, metrics, Smith–Waterman
- [ ] Week 3: consistency, calibration, conformal, deferral policy, DeepGO-SE comparison
- [ ] Week 4: course MVP report and demo
- [ ] Journal extension: temporal holdout, multiple PLMs, full ablations, case studies
