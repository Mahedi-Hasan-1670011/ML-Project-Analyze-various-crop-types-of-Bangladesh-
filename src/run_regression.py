"""Step 4a: compare ALL regression algorithms (target = Production). Same cleaning + 80/20 split."""
import sys, time, warnings
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, seaborn as sns
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (AdaBoostRegressor, ExtraTreesRegressor, GradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from common import *


def models():
    return {
        "Multiple Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=SEED),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1),
    }


def wrap(model, num, cat):
    """Train on log1p(Production); predictions are mapped back to tonnes."""
    return TransformedTargetRegressor(
        regressor=Pipeline([("prep", make_preprocessor(num, cat)), ("model", model)]),
        func=np.log1p, inverse_func=np.expm1)


def main():
    df = load_clean()
    X = df[REG_NUM + REG_CAT]; y = df["Production"]
    Xtr, Xte, ytr, yte = split(X, y)
    pd.DataFrame(Xtr).assign(Production=ytr).to_csv(PROCESSED / "reg_train.csv", index=False)
    pd.DataFrame(Xte).assign(Production=yte).to_csv(PROCESSED / "reg_test.csv", index=False)
    print("train/test", len(Xtr), len(Xte), flush=True)
    rows, preds = [], {}
    cv = KFold(5, shuffle=True, random_state=SEED)
    p_feat = None
    # Simple linear regression baseline (single feature: Area) as in the old project
    simple = Pipeline([("sc", make_preprocessor(["log_Area"], [])), ("m", LinearRegression())])
    allm = {"Simple Linear (Area only)": (simple, True)}
    allm.update({k: (wrap(v, REG_NUM, REG_CAT), False) for k, v in models().items()})
    for name, (est, simple_flag) in allm.items():
        t = time.time()
        if simple_flag:
            est = TransformedTargetRegressor(regressor=simple, func=np.log1p, inverse_func=np.expm1)
        est.fit(Xtr, ytr); tt = time.time() - t
        p = est.predict(Xte); preds[name] = p
        n, k = len(yte), (1 if simple_flag else 10)
        r2 = r2_score(yte, p)
        cvr = cross_val_score(est, Xtr, ytr.map(float), cv=cv, scoring=lambda e, X_, y_: r2_score(np.log1p(y_), np.log1p(np.clip(e.predict(X_), 0, None))), n_jobs=1)
        lt, lp = np.log1p(yte), np.log1p(np.clip(p, 0, None))
        rows.append({"Algorithm": name,
                     "R2 (log scale)": r2_score(lt, lp),
                     "RMSE (log)": mean_squared_error(lt, lp) ** 0.5,
                     "MAE (log)": mean_absolute_error(lt, lp),
                     "R2 (tonnes)": r2,
                     "RMSE (tonnes)": mean_squared_error(yte, p) ** 0.5,
                     "MAE (tonnes)": mean_absolute_error(yte, p),
                     "MAPE (%)": float(np.mean(np.abs((yte - p) / yte)) * 100),
                     "CV R2 log (5-fold)": cvr.mean(), "CV Std": cvr.std(),
                     "Train Time (s)": tt})
        print(f"[reg] {name}: R2log={rows[-1]['R2 (log scale)']:.4f} R2={r2:.4f} t={tt:.1f}s", flush=True)
    res = pd.DataFrame(rows).sort_values("R2 (log scale)", ascending=False).reset_index(drop=True)
    # adjusted R2 on log scale (number of encoded predictors ~ approx via n_features of transformed data)
    res.to_csv(TABLES / "regression_results.csv", index=False)
    open(TABLES / "regression_results.md", "w").write(res.round(4).to_markdown(index=False))
    print(res.round(4).to_string())

    sns.set_theme(style="whitegrid")
    # bars of R2
    plt.figure(figsize=(11, 5))
    m = res.melt(id_vars="Algorithm", value_vars=["R2 (log scale)", "CV R2 log (5-fold)"])
    sns.barplot(data=m, x="Algorithm", y="value", hue="variable"); plt.xticks(rotation=60, ha="right")
    plt.ylabel("R²"); plt.ylim(0, 1.02); plt.title("Regression: R² (log scale) on test set and 5-fold CV")
    plt.tight_layout(); plt.savefig(FIGS / "reg_r2_bars.png", dpi=200); plt.close()
    # error bars
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    sns.barplot(data=res, y="Algorithm", x="RMSE (log)", color="indianred", ax=ax[0])
    sns.barplot(data=res, y="Algorithm", x="MAE (log)", color="steelblue", ax=ax[1]); ax[1].set_yticklabels([])
    ax[0].set_title("RMSE (log scale)"); ax[1].set_title("MAE (log scale)")
    plt.tight_layout(); plt.savefig(FIGS / "reg_error_bars.png", dpi=200); plt.close()
    # predicted vs actual grid (top 6 + simple baseline)
    top = list(res["Algorithm"][:6])
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, n in zip(axes.ravel(), top):
        ax.scatter(np.log1p(yte), np.log1p(np.clip(preds[n], 0, None)), s=6, alpha=0.5)
        lo, hi = np.log1p(yte).min(), np.log1p(yte).max(); ax.plot([lo, hi], [lo, hi], "r--")
        ax.set_title(f"{n} (R²={res.set_index('Algorithm').loc[n, 'R2 (log scale)']:.3f})", fontsize=9)
        ax.set_xlabel("Actual log(1+Production)"); ax.set_ylabel("Predicted")
    for ax in axes.ravel()[len(top):]: ax.axis("off")
    plt.tight_layout(); plt.savefig(FIGS / "reg_pred_vs_actual.png", dpi=200); plt.close()
    # residuals of best
    best = res["Algorithm"][0]
    resid = np.log1p(yte) - np.log1p(np.clip(preds[best], 0, None))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    sns.histplot(resid, kde=True, ax=ax[0]); ax[0].set_title(f"{best}: residual distribution (log)")
    ax[1].scatter(np.log1p(np.clip(preds[best], 0, None)), resid, s=6, alpha=0.5); ax[1].axhline(0, color="r")
    ax[1].set_xlabel("Predicted"); ax[1].set_ylabel("Residual"); ax[1].set_title("Residuals vs predicted")
    plt.tight_layout(); plt.savefig(FIGS / "reg_residuals_best.png", dpi=200); plt.close()
    # time
    plt.figure(figsize=(8, 5)); sns.barplot(data=res.sort_values("Train Time (s)"), y="Algorithm", x="Train Time (s)", color="steelblue")
    plt.xscale("log"); plt.tight_layout(); plt.savefig(FIGS / "reg_train_time.png", dpi=200); plt.close()
    pd.Series({"best": best}).to_json(TABLES / "best_regressor.json")
    print("BEST REGRESSOR:", best)


if __name__ == "__main__":
    main()
