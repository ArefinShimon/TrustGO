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
notebooks/01_week1_data_eda_go_dag.ipynb   data download, provenance manifest, EDA, GO DAG parser + tests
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
## Week 1 results
- Source: UniProtKB/Swiss-Prot release <2026_xx>, experimental GO evidence only
- Proteins with experimental GO: "proteins": 93338,
  "labelled_proteins": 93338,
  "go_terms_in_obo": 48340,

- Annotations — MF: "proteins": 51690,
      "unique_terms": 7846,
      "mean_terms_per_protein": 8.92,
      "terms_with_>=50_proteins": 788,
      "coverage_topK": 0.987,
  BP: "proteins": 63756,
      "unique_terms": 19060,
      "mean_terms_per_protein": 33.55,
      "terms_with_>=50_proteins": 3868,
      "coverage_topK": 0.994
, CC:  "proteins": 68709,
      "unique_terms": 3030,
      "mean_terms_per_protein": 12.06,
      "terms_with_>=50_proteins": 646,
      "coverage_topK": 0.997
- GO DAG:  48340 terms, acyclic, unit tests passed
- Figures: `figures/seq_length_hist.pdf`, `figures/terms_per_protein_by_aspect.pdf`
- [x] Week 1: topic, data provenance, EDA, GO DAG parser with unit tests
- [ ] Week 2: homology-clustered splits, ESM-2 embeddings, DIAMOND + flat baselines
- [ ] Week 3: consistency, calibration, conformal, deferral policy, DeepGO-SE comparison
- [ ] Week 4: course MVP report and demo
- [ ] Journal extension: temporal holdout, multiple PLMs, full ablations, case studies
