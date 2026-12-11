# Project Log

Append newest entries at the bottom. Format: date · who · what · outcome/decision.

## Corrections / change requests
_(none yet — add here)_

## Decisions
| # | Date | Decision | Reason |
|---|------|----------|--------|
| D1 | 2026-12-12 | Restart project from scratch with a clean pipeline structure | Faculty feedback changes the whole workflow |
| D2 | 2026-12-12 | Default app framework: Streamlit (pending confirmation) | Fastest to build and demo |
| D3 | 2026-12-12 | Fixed random_state=42, 80/20 split, scaling fit on train only | Reproducibility, no leakage |

| D4 | 2026-12-12 | App = Streamlit web app; report = LaTeX (IEEEtran) | Confirmed by user |
| D5 | 2026-12-12 | Deadline: Sunday 2026-12-13 (≈1 day) → prioritise: core pipeline first, extras only if time | User |
| D6 | 2026-12-12 | Tasks (from old project): Classification = predict churn; Regression = predict monthly charges; Clustering = customer segmentation | Old algorithm table |
| D7 | 2026-12-12 | Old project used only KNN, Logistic Regression, Linear/Multiple Regression, custom clustering (simple cluster-seeking, maximin, DBSCAN, hierarchical) from labs. New version keeps these and adds the full set of sklearn algorithms | Faculty wants ALL algorithms compared |

## Progress log
| Date | Phase | Activity | Status | Notes |
|------|-------|----------|--------|-------|
| 2026-12-12 | Planning | Faculty feedback received; MASTER_PLAN.md and PROJECT_LOG.md created | ✅ | Workspace was empty |
| | Phase 0 | Download dataset, set up environment | ⬜ | Awaiting go-ahead / dataset files |

| 2026-12-12 | Phase 0-1 | Dataset is SPAS-Dataset-BD (Bangladesh crop production, 4,608 rows), NOT churn. Tasks: classify Crop Name, regress Production, cluster district/crop records. Data issues found: `AP Ratio` leaks Production (and has #DIV/0!), 1 `#REF!` crop row, 1 missing Season, 416 rows with Area=0 | ✅ | Cleaning in src/common.py |
| 2026-12-12 | Phase 1-5 | Wrote src/common.py, run_classification.py, run_regression.py, run_clustering.py, clustering_algos.py | ✅ written, ❌ not run | |
| 2026-12-12 | Phase 3 | Running the scripts failed: Windows Application Control policy blocks scikit-learn's compiled DLL (`_isfinite`) in the project's venv | ⚠️ BLOCKED | Needs the user/IT to allow it. I did not work around it |

## Results registry (fill as we go)
| Task | Best algorithm | Key metric | Value |
|------|----------------|-----------|-------|
| Classification | – | F1 / Accuracy | – |
| Regression | – | R² / RMSE | – |
| Clustering | – | Silhouette | – |

## Issues / blockers
_(none)_

| D8 | 2026-12-12 | Classification target = High vs Low yield (Production/Area vs median), binary (option C). Features: Crop Name, District, Season, log Area, climate. | User choice |
| 2026-12-12 | Phase 3 | run_classification.py rewritten for binary yield target; syntax-checked only. Scripts still cannot run: scikit-learn blocked by Application Control | ?? BLOCKED | |
| 2026-12-12 | Phase 6-7 | Wrote src/train_final.py, app/app.py (Streamlit), SPAS_Colab_Run.ipynb, project_colab.zip, requirements.txt | ? written, not yet run | Colab route chosen (D9) |
| D9 | 2026-12-12 | Experiments run on Kaggle (SPAS_Kaggle_Run.ipynb) because local scikit-learn is blocked | User uses Kaggle |
| D10 | 2026-12-12 | Algorithms restricted to the lab set + 1-2 additions: Classification KNN, Logistic Regression (+Decision Tree, Random Forest); Regression Simple Linear, Multiple Linear (+Decision Tree, Random Forest); Clustering Cluster-Seeking, Maximin, DBSCAN, Hierarchical (+K-Means, Gaussian Mixture). Supersedes the 'all algorithms' plan | User |
| 2026-12-12 | Phase 3-6 | Kaggle results received & extracted. Classification best: Random Forest (acc 0.833, F1 0.832, AUC 0.915). Regression best: Multiple Linear Regression (R2 log 0.946, R2 tonnes 0.963). Clustering auto-pick = DBSCAN but degenerate (2 clusters, 95% in one) -> added validity rule (>=3 clusters, <=5% noise, largest cluster <=90%); expected pick K-Means (k=5). Needs Kaggle re-run | ?? | |
| 2026-12-12 | Phase 5-6 | Kaggle re-run extracted. Final clusterer = K-Means (k=5), test silhouette 0.256. All models saved in models/ | ? | Next: app test, LaTeX report |
| 2026-12-12 | Phase 7 | Prepared repo for Streamlit Community Cloud: compressed classifier.joblib -> classifier.joblib.gz (55.5 MB -> 8.9 MB), pinned scikit-learn==1.6.1 & numpy 2.x in requirements.txt, added .python-version (3.12), .gitignore, README.md, and polished app/app.py | ? | Ready to push to GitHub & deploy on share.streamlit.io |
| 2026-12-12 | Phase 7 | Committed and pushed all 55 project files (commit ed7db0f) to GitHub main: https://github.com/Mahedi-Hasan-1670011/ML-Project-Analyze-various-crop-types-of-Bangladesh- | ? | Ready to deploy on share.streamlit.io |
