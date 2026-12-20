# TrustGO — সপ্তাহভিত্তিক গাইড

প্রতি সপ্তাহের notebook আগের সপ্তাহের ফলের উপর দাঁড়িয়ে আছে, তাই **ক্রম মেনে চালাবেন: 01 → 02 → 03 → 04 → 05**।
ভারী হিসাবগুলো Google Drive-এর `MyDrive/TrustGO/cache/`-এ জমা থাকে। Colab বিচ্ছিন্ন হয়ে গেলে আবার **Run all** দিলে যেখানে থেমেছিল সেখান থেকে চলবে।

প্রতিটা notebook চালানোর নিয়ম একই:
1. Colab খুলুন (https://colab.research.google.com) → File → Open notebook → GitHub ট্যাব → notebook বেছে নিন
2. দরকার হলে Runtime → Change runtime type → **T4 GPU**
3. Runtime → **Run all** → Drive-এর অনুমতি চাইলে Allow দিন
4. শেষে একটা zip ডাউনলোড হবে, আর সব ফাইল Drive-এর `MyDrive/TrustGO/<week>/` ফোল্ডারেও থাকবে
5. File → Save a copy in GitHub দিয়ে output সহ notebook repo-তে রাখুন

---

## Week 1 — `01_week1_data_eda_go_dag.ipynb`
**Runtime:** CPU · **সময়:** ১৫–২০ মিনিট (প্রথমবার ০.৭ GB ডাউনলোড)

**কী করে:** UniProt Swiss-Prot থেকে শুধু ল্যাবে প্রমাণিত GO annotation সহ প্রোটিন নিয়ে ডেটাসেট বানায়। এরপর provenance manifest (release, SHA-256), EDA plot, আর GO DAG parser তৈরি করে, unit test সহ।

**Output:** `results/data_manifest.csv`, `week1_summary.json`, তিনটা ontology-র top-100 term, দুটো plot

**শেষে যা করবেন:** `results/` আর `figures/` Drive-এ কপি করুন (notebook-এর শেষ cell, অথবা আগের গাইডের কোড)।

---

## Week 2 — `02_week2_splits_embeddings_baselines.ipynb`
**Runtime:** T4 GPU · **সময়:** ১–২ ঘণ্টা

**কী করে:**
- MMseqs2 দিয়ে ৩০% identity-তে cluster করে train/val/calib/test = ৭০/১০/১০/১০ ভাগ
- DIAMOND দিয়ে leakage যাচাই
- শুধু train ডেটা থেকে label space (≥৫০টা প্রোটিনে আছে এমন term)
- ESM-2 35M embedding
- Baseline: naive, DIAMOND top-hit আর weighted, ESM-2 linear আর MLP, ± propagation
- Smith–Waterman বনাম DIAMOND তুলনা

**Output (`week2/`):** `split_summary.csv`, `leakage_check.csv`, `label_space_summary.csv`, `baselines_split30.csv`, `table2_rows.tex`, তিনটা figure। এছাড়া প্রতিটা method-এর score Drive-এর `cache/scores/`-এ জমা থাকে, যা Week 3-এর input।

**বাড়তি (সময় থাকলে):** প্রথম cell-এ `SPLITS_TO_RUN = [30, 50, 70]` আর `EMBED_MODELS`-এ `'esm2_t30_150M_UR50D'` যোগ করে আবার চালান। না করলেও চলবে, Week 4 নিজেই এগুলো বানিয়ে নেবে।

---

## Week 3 — `03_week3_conformal_deferral.ipynb`
**Runtime:** CPU যথেষ্ট (deep ensemble-এর জন্য GPU থাকলে দ্রুত হয়) · **সময়:** ২০–৬০ মিনিট

**কী করে:**
1. **Calibration:** temperature আর Platt scaling, তারপর ECE, Brier আর reliability diagram
2. **Max-propagation + conformal risk control:** marginal আর Mondrian (identity bin অনুযায়ী) দুইভাবে। দেখায় test-এর গড় FNR লক্ষ্যমাত্রা α-এর নিচে থাকছে কি না, set কত বড়, আর hierarchy violation শূন্য কি না।
3. **Deferral:** TrustGO-কে random, max-probability, entropy, set size, শুধু homology আর deep ensemble-এর সাথে তুলনা করে। মাপা হয় AURC, আর ৫/১০/২০% review budget-এ কত শতাংশ ভুল ধরা পড়ল।
4. **(ঐচ্ছিক) DeepGO-SE:** `MyDrive/TrustGO/external/deepgose_MFO.tsv` ফাইল রাখলে (কলাম: protein, term, score) একই কাঠামোতে মূল্যায়ন করে। ন্যায্য তুলনার জন্য DeepGO-SE-কে আমাদের train split-এ আবার train করতে হবে। DeepGO-SE পেপারে দেওয়া অফিসিয়াল GitHub repository-র README দেখুন।

**Output (`week3/`):** `calibration.csv`, `conformal.csv`, `risk_vs_alpha.csv`, `risk_by_identity.csv`, `deferral_policies.csv`, `latex_rows_week3.tex`, আর চারটা figure: reliability, risk vs α, risk by identity, risk–coverage।

**"ভুল" (error) বলতে কী:** যে প্রোটিনের prediction set-এর F1 ০.৫-এর কম। আর risk = ১ − F1।

**স্যারকে যা দেখাবেন:**
- risk vs α ছবি: test-এর FNR লক্ষ্যমাত্রার রেখার কাছে বা নিচে থাকে
- Mondrian কম identity-র প্রোটিনে ঝুঁকি নিয়ন্ত্রণ করে কি না
- risk–coverage ছবিতে TrustGO-র রেখা অন্যদের চেয়ে নিচে কি না

---

## Week 4 — `04_week4_ablation_robustness.ipynb`
**Runtime:** T4 GPU · **সময়:** ১–৩ ঘণ্টা (BP সবচেয়ে ধীর)

**কী করে:**
1. **৫টা seed-এ মূল ফল** (৩০% split, ESM-2 35M MLP): mean ± 95% CI
2. **Ablation:** একে একে বাদ দিয়ে দেখা হয় max-propagation, conformal, homology, uncertainty আর Mondrian
3. **Statistical test:** TrustGO বনাম প্রতিটা deferral পদ্ধতি, paired bootstrap দিয়ে, Holm correction সহ
4. **Robustness:** ৩০/৫০/৭০% split × ESM-2 35M/150M × seed। যা আগে থেকে নেই, notebook নিজেই বানিয়ে নেয়।

**Output (`week4/`):** `main_mean_ci.csv`, `ablation.csv`, `stat_tests.csv`, `robustness_mean.csv`, `latex_rows_week4.tex`

**সময় কম থাকলে:** প্রথম cell-এ `SEEDS = [42, 43, 44]` আর `ROBUST_SEEDS = [42]` দিন।

**এই সপ্তাহে আরও:** কোর্সের রিপোর্ট আর demo। পেপারের Table 2, ablation আর robustness টেবিলে `latex_rows_week4.tex`-এর লাইন বসান।

---

## Journal — `05_journal_temporal_prott5_cases.ipynb` (কোর্সের পরে)
**Runtime:** T4 GPU · **সময়:** ১–৩ ঘণ্টা (দুটো বড় ডাউনলোড: পুরনো release প্রায় ০.৫–০.৭ GB, ProtT5 embedding প্রায় ১.৩ GB)

**কী করে:**
1. **Temporal holdout:** পুরনো Swiss-Prot release (ডিফল্ট `2024_01`) দিয়ে train, আর এখনকার release-এ নতুন annotation পাওয়া প্রোটিন দিয়ে test। NK মানে আগে কোনো annotation ছিল না, LK মানে অন্য ontology-তে ছিল। Calibration পুরনো ডেটায় করা হয়, তাই এখানে দেখা যায় distribution shift-এ নিশ্চয়তা কতটা টেকে।
2. **ProtT5 backbone:** UniProt-এর প্রকাশিত per-protein embedding (`per-protein.h5`) দিয়ে, নিজেদের GPU লাগে না। ESM-2-এর সাথে একই প্রোটিনে তুলনা করা হয়।
3. **Case study:** সঠিকভাবে গ্রহণ, সঠিকভাবে defer, আর ব্যর্থতার উদাহরণ। UniProt লিংক আর GO term-এর নাম সহ, পেপারের টেবিলের জন্য।

**পুরনো release ডাউনলোড না হলে:** `OLD_RELEASE`-এ অন্য release দিন, যেমন `'2023_01'`।

**Output (`journal/`):** `temporal_holdout.csv`, `backbones_prott5.csv`, `case_studies.csv`, `latex_rows_cases.tex`

---

## Tracker-এর জন্য লেখা

**Week 3 Progress**
> • Calibration of ESM-2 scores (temperature, Platt): ECE, Brier, reliability diagrams.
> • Max-propagation + conformal risk control (marginal and Mondrian by identity bin) on the calibration split; empirical FNR vs. target α, set size, 0% hierarchy violations.
> • Homology-aware deferral (conformal set size + DIAMOND identity, weight chosen on validation) compared with random, max-probability, entropy, set-size, homology-only and deep-ensemble policies: AURC and errors captured at 5/10/20% review budgets.
> • 9 new unit tests (28 total), including an empirical check of the conformal guarantee.

**Week 4 Progress**
> • Main results over 5 seeds (mean ± 95% CI); ablation of each component; paired bootstrap tests with Holm correction against all deferral baselines.
> • Robustness across 30/50/70% identity splits and ESM-2 35M/150M.
> • Course report, demo and paper draft v1 with final tables.

যে কাজ সত্যিই হয়েছে শুধু সেটুকু রাখবেন। ফলের মূল সংখ্যা যোগ করবেন, যেমন MF-এ empirical FNR কত (α = ০.১০-এ), আর ১০% budget-এ কত শতাংশ ভুল ধরা পড়েছে।

---

## কোড যাচাই
```bash
pip install numpy pandas scikit-learn pytest
python -m pytest -q tests      # 28 passed
```
