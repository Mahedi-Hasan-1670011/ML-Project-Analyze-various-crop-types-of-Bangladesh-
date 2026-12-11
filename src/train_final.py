"""Step 5: train the final (best) model of each type, tune lightly, evaluate on the held-out 20%, save for the app."""
import sys, json, warnings
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
warnings.filterwarnings("ignore")
import joblib, numpy as np, pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
                             r2_score, roc_auc_score, silhouette_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from common import *
import run_classification as RC, run_regression as RR, run_clustering as RK

# light search spaces keyed by algorithm name ----------------------------------------
GRIDS = {
    "Random Forest": {"n_estimators": [200, 400], "max_depth": [None, 10, 20], "min_samples_leaf": [1, 2, 4]},
    "Extra Trees": {"n_estimators": [200, 400], "max_depth": [None, 10, 20], "min_samples_leaf": [1, 2, 4]},
    "Gradient Boosting": {"n_estimators": [100, 200, 300], "learning_rate": [0.03, 0.05, 0.1], "max_depth": [2, 3, 4]},
    "XGBoost": {"n_estimators": [150, 300], "learning_rate": [0.03, 0.05, 0.1], "max_depth": [3, 5, 7]},
    "LightGBM": {"n_estimators": [150, 300], "learning_rate": [0.03, 0.05, 0.1], "num_leaves": [15, 31, 63]},
    "KNN": {"n_neighbors": [3, 5, 7, 11], "weights": ["uniform", "distance"]},
    "SVM (RBF)": {"C": [0.5, 1, 3, 10], "gamma": ["scale", 0.05, 0.2]},
    "SVR (RBF)": {"C": [1, 3, 10, 30], "gamma": ["scale", 0.05, 0.2]},
    "Decision Tree": {"max_depth": [None, 6, 10, 16], "min_samples_leaf": [1, 2, 5]},
    "Logistic Regression": {"C": [0.1, 1, 10, 100]},
}


def tune(est, name, prefix, X, y, cv, scoring):
    g = GRIDS.get(name)
    if not g:
        return est.fit(X, y), {}
    rs = RandomizedSearchCV(est, {prefix + k: v for k, v in g.items()}, n_iter=8, cv=cv, scoring=scoring,
                            random_state=SEED, n_jobs=1, refit=True).fit(X, y)
    print(f"  tuned {name}: {rs.best_params_} cv={rs.best_score_:.4f}", flush=True)
    return rs.best_estimator_, rs.best_params_


def main():
    meta = {}
    df = load_clean()
    # ---------------- classification ----------------
    name = json.load(open(TABLES / "best_classifier.json"))["best"]
    print("Final classifier:", name)
    df["Yield"] = df["Production"] / df["Area"]
    thr = float(df["Yield"].median())
    le = LabelEncoder().fit(["Low yield", "High yield"])
    y = le.transform(np.where(df["Yield"] > thr, "High yield", "Low yield"))
    X = df[CLF_NUM + CLF_CAT]
    Xtr, Xte, ytr, yte = split(X, y, stratify=y)
    pipe = Pipeline([("prep", make_preprocessor(CLF_NUM, CLF_CAT)), ("model", RC.models()[name])])
    pipe, bp = tune(pipe, name, "model__", Xtr, ytr, StratifiedKFold(3, shuffle=True, random_state=SEED), "f1_macro")
    p = pipe.predict(Xte)
    clf_m = {"algorithm": name, "accuracy": accuracy_score(yte, p), "f1_macro": f1_score(yte, p, average="macro")}
    if hasattr(pipe, "predict_proba"):
        clf_m["roc_auc"] = roc_auc_score(yte, pipe.predict_proba(Xte)[:, 1])
    joblib.dump({"pipeline": pipe, "classes": list(le.classes_), "yield_threshold": thr}, MODELS / "classifier.joblib")
    meta["classification"] = {**clf_m, "params": {k: str(v) for k, v in bp.items()}, "yield_threshold": thr}
    print(clf_m)

    # ---------------- regression ----------------
    name = json.load(open(TABLES / "best_regressor.json"))["best"]
    print("Final regressor:", name)
    Xr, yr = df[REG_NUM + REG_CAT], df["Production"]
    Xtr, Xte, ytr, yte = split(Xr, yr)
    base = RR.models().get(name) or RR.LinearRegression()
    est = RR.wrap(base, REG_NUM, REG_CAT)
    est, bp = tune(est, name, "regressor__model__", Xtr, ytr, KFold(3, shuffle=True, random_state=SEED),
                    lambda e, X_, y_: r2_score(np.log1p(y_), np.log1p(np.clip(e.predict(X_), 0, None))))
    # tune() scored on raw tonnes via the wrapper; that is fine for ranking parameters
    p = est.predict(Xte); lt, lp = np.log1p(yte), np.log1p(np.clip(p, 0, None))
    reg_m = {"algorithm": name, "r2_log": r2_score(lt, lp), "rmse_log": mean_squared_error(lt, lp) ** .5,
             "mae_log": mean_absolute_error(lt, lp), "r2_tonnes": r2_score(yte, p),
             "mae_tonnes": mean_absolute_error(yte, p)}
    joblib.dump(est, MODELS / "regressor.joblib")
    meta["regression"] = {**reg_m, "params": {k: str(v) for k, v in bp.items()}}
    print(reg_m)

    # ---------------- clustering ----------------
    cb = json.load(open(TABLES / "best_clusterer.json"))
    name = cb["best"]; print("Final clusterer:", name)
    dfc = RK.add_yield(df)
    Xtr_df, Xte_df, itr, ite = split(dfc[CLU_COLS], np.arange(len(dfc)))
    sc = StandardScaler().fit(Xtr_df)
    a = RK.make_algos(int(cb["k"]), cb["eps"], cb["T"])[name]
    Xtr_s, Xte_s = sc.transform(Xtr_df), sc.transform(Xte_df)
    if hasattr(a, "predict"):
        a.fit(Xtr_s); lab_te = a.predict(Xte_s)
    else:  # fit + nearest-neighbour assignment
        from sklearn.neighbors import KNeighborsClassifier
        lab = a.fit_predict(Xtr_s); a = KNeighborsClassifier(1).fit(Xtr_s, lab); lab_te = a.predict(Xte_s)
    ok = lab_te != -1
    clu_m = {"algorithm": name, "k": cb["k"], "silhouette_test": float(silhouette_score(Xte_s[ok], lab_te[ok]))}
    joblib.dump({"scaler": sc, "model": a, "columns": CLU_COLS}, MODELS / "clusterer.joblib")
    meta["clustering"] = clu_m
    print(clu_m)

    # ---------------- lookups for the app ----------------
    meta["lookups"] = {
        "districts": sorted(df["District"].unique().tolist()),
        "crops": sorted(df["Crop Name"].unique().tolist()),
        "seasons": sorted(df["Season"].unique().tolist()),
        "crop_climate": df.groupby("Crop Name")[CLIMATE + ["Season"]].first().to_dict(orient="index"),
    }
    json.dump(meta, open(MODELS / "meta.json", "w"), indent=2, default=str)
    print("saved models + meta.json")


if __name__ == "__main__":
    main()
