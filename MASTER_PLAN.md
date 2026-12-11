# Master Plan — ML Lab Project

Dataset: https://data.mendeley.com/datasets/cphdw4z5kw/2
Status legend: ⬜ todo · 🔄 in progress · ✅ done · ⚠️ blocked/needs decision

## Confirmed (2026-12-12)
- **Deadline: Sunday 13/12/2026** (about 1 day left) → build order: data → classification → regression → clustering → final models → app → report. Hyperparameter tuning, t-SNE, extra algorithms are optional.
- **Web app:** Streamlit. **Report:** LaTeX (IEEEtran, Overleaf).
- **Tasks (from old project):** Classification = predict customer **churn**; Regression = predict **monthly charges**; Clustering = **customer segmentation**.
- **Old algorithms:** KNN, Logistic Regression (Lab 3/5); Simple & Multiple Linear Regression (Lab 4); Simple cluster-seeking, Maximin (Lab 7), DBSCAN (Lab 8), Hierarchical (Lab 9). These are kept as the baseline in the new comparison. Cluster-seeking and maximin are lab-coded algorithms, so I'll reimplement them in `src/` and compare them with K-Means, GMM, etc.
- Churn is usually imbalanced, so accuracy alone is misleading. We'll rank by F1/ROC-AUC and recall on the churn class.
- **Don't leak the target:** exclude `churn` from the regression and clustering features. For regression, drop columns derived from monthly charges (e.g. total charges).

## Decision: restart from scratch?
Yes — rebuild cleanly. The faculty's required flow (preprocess → 80/20 split → compare all models → pick best → deploy) is a pipeline, and a fresh, reproducible structure is easier than patching old code. Reuse old code only for ideas.

## Target folder structure
```
ML Lab Project/
├── MASTER_PLAN.md / PROJECT_LOG.md
├── data/raw/            # original Mendeley files (never edited)
├── data/processed/      # cleaned data, train/test CSVs
├── notebooks/           # 01_eda, 02_preprocess, 03_classification, 04_regression, 05_clustering
├── src/                 # reusable python (preprocess.py, evaluate.py, train_final.py)
├── results/tables/      # metric comparison CSVs
├── results/figures/     # confusion matrices, bar charts, ROC, etc.
├── models/              # saved best models (.joblib) + preprocessor
├── app/                 # web app (Streamlit or Flask)
├── report/              # IEEE report (LaTeX/Word), max 6 pages
└── requirements.txt
```

## Phases

### Phase 0 — Setup & dataset understanding ⬜
- [ ] Download dataset into `data/raw/`; read its description (features, target, size, license)
- [ ] Create venv + `requirements.txt` (pandas, numpy, scikit-learn, matplotlib, seaborn, xgboost, lightgbm, joblib, streamlit)
- [ ] Define the three tasks on this dataset:
  - **Classification target:** ___ (TBD after seeing data)
  - **Regression target:** ___ (a numeric column)
  - **Clustering:** unsupervised on features; target (if any) used only for external validation
- [ ] Fix `random_state=42` everywhere

### Phase 1 — EDA & Preprocessing (Faculty #1) ⬜
- [ ] EDA: shape, dtypes, missing values, duplicates, class balance, distributions, correlation heatmap
- [ ] Clean: duplicates, missing values (impute), outliers (IQR/clip, documented)
- [ ] Encode categoricals, scale numerics (fit scaler on **train only** to avoid leakage)
- [ ] Handle class imbalance if present (class_weight / SMOTE on train only)
- [ ] Feature selection if many features
- [ ] Save cleaned data + sklearn `Pipeline`/`ColumnTransformer`

### Phase 2 — Split (Faculty #2) ⬜
- [ ] 80% train / 20% test, `stratify` for classification, `random_state=42`
- [ ] Save splits; test set is touched only for final evaluation
- [ ] Use 5-fold CV on train for tuning/stability

### Phase 3 — Classification comparison (Faculty #3) ⬜
Algorithms: Logistic Regression, KNN, Naive Bayes, Decision Tree, Random Forest, SVM, Gradient Boosting, AdaBoost, XGBoost, LightGBM, MLP (ANN), (optional LDA/QDA, Extra Trees)
- [ ] Metrics: Accuracy, Precision, Recall, F1 (macro/weighted), ROC-AUC, MCC, Cohen's kappa, CV mean±std, train time
- [ ] Side-by-side table (CSV + report-ready)
- [ ] Graphs (seaborn/matplotlib): confusion matrix per model (heatmap grid), metric bar chart, ROC curves, radar/heatmap of metrics, training-time chart, feature importance of best model
- [ ] Pick best classifier (justify: F1/MCC first, then speed/interpretability)

### Phase 4 — Regression comparison (Faculty #4) ⬜
Algorithms: Linear, Ridge, Lasso, ElasticNet, KNN, Decision Tree, Random Forest, Gradient Boosting, SVR, XGBoost, LightGBM, MLP
- [ ] Same preprocessing + 80/20 split
- [ ] Metrics: MAE, MSE, RMSE, R², Adjusted R², MAPE, CV R²
- [ ] Table + graphs: predicted-vs-actual, residual plots, metric bar charts, error distribution
- [ ] Pick best regressor

### Phase 5 — Clustering comparison (Faculty #4) ⬜
Algorithms: K-Means, MiniBatch K-Means, Agglomerative, DBSCAN, Gaussian Mixture, Birch, (Spectral/OPTICS if dataset size allows)
- [ ] 80/20 split: fit on train, assign/predict on test (algorithms without `predict` → use nearest-centroid/KNN on fitted labels, documented)
- [ ] Choose k via elbow + silhouette
- [ ] Metrics (internal): Silhouette, Davies-Bouldin, Calinski-Harabasz; (external, if labels exist): ARI, NMI, Homogeneity, Completeness, V-measure
- [ ] Graphs: elbow, silhouette plot, PCA/t-SNE 2D cluster scatter, metric comparison table/bars
- [ ] Pick best clusterer

### Phase 6 — Final model training (Faculty #5) ⬜
- [ ] Hyperparameter tuning (GridSearch/RandomizedSearch) for best of each type
- [ ] Retrain on train set, final evaluation on test set; save `models/*.joblib`
- [ ] Model card: inputs, outputs, metrics

### Phase 7 — Web/Mobile app (Faculty #6) ⬜
- [ ] Recommendation: **Streamlit** web app (fast, pure Python, easy demo; deployable free on Streamlit Cloud). Alternative: Flask + HTML, or Flutter (heavier)
- [ ] Pages: input form → classification result + regression prediction + cluster/segment; results/metrics dashboard page
- [ ] Input validation, loading saved preprocessor + models
- [ ] Test with sample inputs; screenshots for report

### Phase 8 — IEEE Report, max 6 pages (Faculty #7) ⬜
Template: IEEE conference (LaTeX `IEEEtran` via Overleaf, or the Word template), two columns.
| Section | Content | Budget |
|---|---|---|
| Abstract | What it is, gap in prior work, how built, output/results | ~200 words |
| Introduction | Problem, motivation, contribution | 0.5 p |
| Literature Review | 6–10 similar projects/papers, their gaps, how ours is better (table) | 1 p |
| Methodology | Dataset, preprocessing, split, algorithms, metrics, system architecture | 1.25 p |
| Results & Analysis | Comparison tables, confusion matrices, regression/clustering plots, written interpretation | 2 p |
| Conclusion & Future Work | Findings, limitations, next steps | 0.5 p |
| References | IEEE style, ≥10 | 0.75 p |
- [ ] Collect literature (Google Scholar/IEEE Xplore) — verify every citation really exists
- [ ] Draft → figures → proofread → check page limit and plagiarism

### Phase 9 — Final review & submission ⬜
- [ ] Run everything top-to-bottom on a clean environment
- [ ] README with run instructions; zip code, report, app, slides/demo
- [ ] Rehearse faculty demo

## Open questions
1. What is the dataset's target(s)? (to define classification/regression/clustering tasks)
2. Web or mobile app? (default Streamlit)
3. Report: LaTeX or Word? Any faculty-supplied template?
4. Deadline / demo date?
5. Old project: anything worth keeping (UI, results)?

## Risks
- Data leakage (scaling/SMOTE before split) → use pipelines, fit on train only
- Dataset may lack a natural numeric target → pick a sensible one with faculty's approval
- Slow models (SVM, spectral) on large data → subsample for tuning only
- 6-page limit → keep figures compact, use grid subplots
