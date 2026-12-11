# SPAS — Smart Production Analysis for Bangladesh Crops

Machine Learning Lab Project built on the **Seasonal Crop Production and Agro-Climatic Dataset of Bangladesh (SPAS-Dataset-BD)** ([Mendeley Data `cphdw4z5kw/2`](https://data.mendeley.com/datasets/cphdw4z5kw/2)).

## Project Pipeline & Selected Best Models
1. **Preprocessing (`src/common.py`):** Removed target-leaking `AP Ratio` (`#DIV/0!`), removed 1 `#REF!` spreadsheet error row, normalized text/calendar columns, imputed missing `Season` via crop-level mode, filtered uncultivated (`Area == 0` or `Production == 0`) rows (4,185 clean records across 64 districts and 72 crops), applied log transforms (`log1p`), and fitted `StandardScaler` + `OneHotEncoder` strictly on the **80% training split** (`random_state=42`).
2. **Classification (`src/run_classification.py`):** Binary High vs Low Yield (`Production / Area` vs median threshold `2.53 t/acre`). Compared KNN, Logistic Regression, Decision Tree, and Random Forest.
   - **Selected Best:** **Random Forest** (Test Accuracy `0.831`, Macro F1 `0.831`, ROC-AUC `0.915`).
3. **Regression (`src/run_regression.py`):** Predicting total `Production` (tonnes) via `TransformedTargetRegressor(log1p/expm1)`. Compared Simple Linear Regression (`Area` only), Multiple Linear Regression, Decision Tree, and Random Forest.
   - **Selected Best:** **Multiple Linear Regression** (Test $R^2_{\log} = 0.946$, $R^2_{\text{tonnes}} = 0.963$, $\text{MAE} = 3,905\text{ t}$).
4. **Clustering (`src/run_clustering.py`):** Agro-climatic & production segmentation across 9 standardized features. Compared Simple Cluster-Seeking, Maximin, DBSCAN, Hierarchical (Ward), K-Means, and Gaussian Mixture.
   - **Selected Best:** **K-Means ($k=5$)** (Test Silhouette `0.256`, 5 interpretable agro-climatic farm segments).
5. **Web Application (`app/app.py`):** Interactive 4-tab Streamlit app integrating all three trained models (`models/`) and the full experimental comparison dashboard (`results/`).

---

## Deploy Free on Streamlit Community Cloud (3 Steps)

1. **Create a new GitHub repository** (e.g., `spas-crop-ml`) at [https://github.com/new](https://github.com/new) (leave *Add README / .gitignore* unchecked).
2. **Push this folder to GitHub** from PowerShell inside `D:\ML Lab Project`:
   ```powershell
   git add .
   git commit -m "Initial commit: SPAS ML pipeline, trained models, and Streamlit app"
   git branch -M main
   git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
   git push -u origin main
   ```
3. **Deploy on Streamlit Community Cloud:**
   - Go to [https://share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
   - Click **Create app** → select your repository (`<YOUR_USERNAME>/<YOUR_REPO>`), branch `main`, and set **Main file path** to:
     ```text
     app/app.py
     ```
   - Click **Deploy!** (Streamlit automatically uses `.python-version` = `3.12` and `requirements.txt` with `scikit-learn==1.6.1`).
