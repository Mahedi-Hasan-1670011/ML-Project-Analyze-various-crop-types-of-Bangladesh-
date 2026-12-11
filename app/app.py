"""Streamlit app: crop yield class, production forecast and farm-condition segment.
Run locally:  streamlit run app/app.py
Streamlit Cloud entrypoint:  app/app.py"""
import gzip
import io
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CLIMATE = [
    "Avg Temp",
    "Avg Humidity",
    "Max Temp",
    "Min Temp",
    "Max Relative Humidity",
    "Min Relative Humidity",
]

SEGMENT_DESCRIPTIONS = {
    0: "Small-to-mid cultivated areas in warm, humid conditions with solid yield.",
    1: "Mid-sized cultivated areas in cooler, moderately dry conditions.",
    2: "Hot, low-humidity stress conditions associated with lower crop yield.",
    3: "Mid-sized cultivated areas in cool, high-humidity winter/Rabi conditions.",
    4: "Large-scale cultivation zones achieving the highest total production and yield.",
}

st.set_page_config(page_title="SPAS Crop Intelligence", page_icon="🌾", layout="wide")


def _load_joblib(path_no_gz: Path):
    gz_path = path_no_gz.with_suffix(path_no_gz.suffix + ".gz")
    if gz_path.exists():
        return joblib.load(io.BytesIO(gzip.decompress(gz_path.read_bytes())))
    return joblib.load(path_no_gz)


def _fit_from_clean_data(meta_data: dict):
    """Fast (~1 s) exact fallback if cloud scikit-learn version differs from Kaggle's pickle."""
    from sklearn.cluster import KMeans
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    import common as C

    df = C.load_clean()
    df["Yield"] = df["Production"] / df["Area"]
    thr = float(df["Yield"].median())
    le = LabelEncoder().fit(["Low yield", "High yield"])
    y = le.transform(np.where(df["Yield"] > thr, "High yield", "Low yield"))
    Xtr, _, ytr, _ = C.split(df[C.CLF_NUM + C.CLF_CAT], y, stratify=y)
    clf_pipe = Pipeline(
        [
            ("prep", C.make_preprocessor(C.CLF_NUM, C.CLF_CAT)),
            ("model", RandomForestClassifier(n_estimators=400, min_samples_leaf=1, random_state=C.SEED, n_jobs=-1)),
        ]
    ).fit(Xtr, ytr)
    clf_obj = {"pipeline": clf_pipe, "classes": list(le.classes_), "yield_threshold": thr}

    Xr_tr, _, yr_tr, _ = C.split(df[C.REG_NUM + C.REG_CAT], df["Production"])
    reg_obj = TransformedTargetRegressor(
        regressor=Pipeline([("prep", C.make_preprocessor(C.REG_NUM, C.REG_CAT)), ("model", LinearRegression())]),
        func=np.log1p,
        inverse_func=np.expm1,
    ).fit(Xr_tr, yr_tr)

    dfc = df.copy()
    dfc["log_Yield"] = dfc["log_Production"] - dfc["log_Area"]
    Xc_tr, _, _, _ = C.split(dfc[C.CLU_COLS], np.arange(len(dfc)))
    sc = StandardScaler().fit(Xc_tr)
    k = int(meta_data["clustering"].get("k", 5))
    km = KMeans(n_clusters=k, n_init=10, random_state=C.SEED).fit(sc.transform(Xc_tr))
    clu_obj = {"scaler": sc, "model": km, "columns": C.CLU_COLS}
    return clf_obj, reg_obj, clu_obj


@st.cache_resource
def load():
    m = ROOT / "models"
    with open(m / "meta.json", encoding="utf-8") as f:
        meta_data = json.load(f)
    L_tmp = meta_data["lookups"]
    crop0 = L_tmp["crops"][0]
    d0 = L_tmp["crop_climate"][crop0]
    sample = pd.DataFrame(
        [
            {
                "log_Area": np.log1p(500.0),
                **{c: float(d0[c]) for c in CLIMATE},
                "Season": d0["Season"],
                "Crop Name": crop0,
                "District": L_tmp["districts"][0],
            }
        ]
    )
    try:
        clf_obj = _load_joblib(m / "classifier.joblib")
        reg_obj = _load_joblib(m / "regressor.joblib")
        clu_obj = _load_joblib(m / "clusterer.joblib")
        # Smoke-test 1-row inference to ensure full cross-version compatibility
        _ = clf_obj["pipeline"].predict(sample)
        p0 = max(float(reg_obj.predict(sample)[0]), 0.0)
        crow0 = pd.DataFrame(
            [
                {
                    **{c: float(d0[c]) for c in CLIMATE},
                    "log_Area": np.log1p(500.0),
                    "log_Production": np.log1p(p0),
                    "log_Yield": np.log1p(p0) - np.log1p(500.0),
                }
            ]
        )[clu_obj["columns"]]
        _ = clu_obj["model"].predict(clu_obj["scaler"].transform(crow0))
    except Exception:
        clf_obj, reg_obj, clu_obj = _fit_from_clean_data(meta_data)
    return clf_obj, reg_obj, clu_obj, meta_data


try:
    clf, reg, clu, meta = load()
except Exception as e:
    st.error(f"Models failed to initialize ({e}).")
    st.stop()

L = meta["lookups"]
st.title("🌾 SPAS — Smart Production Analysis for Bangladesh Crops")
st.caption(
    "Integrated ML decision-support app trained on the SPAS Bangladesh dataset: "
    "Yield Classification · Production Regression · Agro-Climatic Clustering."
)

with st.sidebar:
    st.header("Farm & Climate Inputs")
    district = st.selectbox("District", L["districts"])
    crop = st.selectbox("Crop", L["crops"])
    area = st.number_input("Cultivated area (acres)", min_value=1.0, value=500.0, step=10.0)
    d = L["crop_climate"][crop]
    st.subheader("Climate (defaults from crop's typical profile)")
    season = st.selectbox("Season", L["seasons"], index=L["seasons"].index(d["Season"]))
    vals = {c: st.number_input(c, value=float(d[c])) for c in CLIMATE}

row = pd.DataFrame(
    [{"log_Area": np.log1p(area), **vals, "Season": season, "Crop Name": crop, "District": district}]
)
pred_prod = max(float(reg.predict(row)[0]), 0.0)

t1, t2, t3, t4 = st.tabs(
    ["1. Yield Classification", "2. Production Forecast", "3. Condition Segment", "4. Model Comparison"]
)

with t1:
    pipe = clf["pipeline"]
    pred = int(pipe.predict(row)[0])
    label = clf["classes"][pred]
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted Yield Class", label)
    if hasattr(pipe, "predict_proba"):
        pr = pipe.predict_proba(row)[0]
        c2.metric("Probability of High Yield", f"{pr[clf['classes'].index('High yield')]:.1%}")
    c3.metric("Median Yield Threshold", f"{clf['yield_threshold']:.2f} t/acre")
    st.info(
        f"**Selected Best Classifier:** {meta['classification']['algorithm']} — "
        f"Test Accuracy: **{meta['classification']['accuracy']:.3f}** | "
        f"Macro F1: **{meta['classification']['f1_macro']:.3f}** | "
        f"ROC-AUC: **{meta['classification'].get('roc_auc', 0.0):.3f}**."
    )

with t2:
    c1, c2 = st.columns(2)
    c1.metric("Predicted Production", f"{pred_prod:,.1f} tonnes")
    c2.metric("Implied Yield", f"{pred_prod / area:.2f} tonnes / acre")
    r = meta["regression"]
    st.info(
        f"**Selected Best Regressor:** {r['algorithm']} — "
        f"Test R² (log scale): **{r['r2_log']:.3f}** | "
        f"Test R² (tonnes): **{r['r2_tonnes']:.3f}** | "
        f"RMSE (log): **{r['rmse_log']:.3f}**."
    )

with t3:
    crow = pd.DataFrame(
        [
            {
                **vals,
                "log_Area": np.log1p(area),
                "log_Production": np.log1p(pred_prod),
                "log_Yield": np.log1p(pred_prod) - np.log1p(area),
            }
        ]
    )[clu["columns"]]
    lab = int(clu["model"].predict(clu["scaler"].transform(crow))[0])
    c1, c2 = st.columns([1, 2])
    c1.metric("Assigned Cluster Segment", f"Cluster {lab}" if lab != -1 else "Noise / Outlier")
    desc = SEGMENT_DESCRIPTIONS.get(lab, "District-crop record grouped by area, production, yield, and climate.")
    c2.success(f"**Segment Interpretation:** {desc}")
    st.info(
        f"**Selected Best Clusterer:** {meta['clustering']['algorithm']} "
        f"(k = {meta['clustering']['k']}, Test Silhouette = **{meta['clustering']['silhouette_test']:.3f}**)."
    )
    prof = ROOT / "results" / "tables" / "cluster_profiles_best.csv"
    if prof.exists():
        st.subheader("Cluster Centroid Profiles (Training Set Means)")
        st.dataframe(pd.read_csv(prof), use_container_width=True)

with t4:
    st.subheader("Side-by-Side Algorithm Comparison (80% Train / 20% Test)")
    sections = [
        ("Classification (High vs Low Yield)", "classification", "clf_"),
        ("Regression (Crop Production)", "regression", "reg_"),
        ("Clustering (Agro-Climatic Segmentation)", "clustering", "clu_"),
    ]
    for title, task, prefix in sections:
        st.markdown(f"### {title}")
        f = ROOT / "results" / "tables" / f"{task}_results.csv"
        if f.exists():
            st.dataframe(pd.read_csv(f).round(4), use_container_width=True)
        imgs = sorted((ROOT / "results" / "figures").glob(f"{prefix}*.png"))
        if imgs:
            cols = st.columns(2)
            for idx, img in enumerate(imgs):
                cols[idx % 2].image(str(img), caption=img.stem, use_container_width=True)
