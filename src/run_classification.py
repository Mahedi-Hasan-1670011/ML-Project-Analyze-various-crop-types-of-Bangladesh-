"""Step 1-3: preprocessing, 80/20 split, compare ALL classification algorithms (target = High vs Low yield, Production/Area vs median)."""
import sys, time, warnings
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, seaborn as sns
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from common import *


def models():
    return {
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
    }


def main():
    log = lambda m: print("[prep]", m, flush=True)
    df = load_clean(log)
    df.to_csv(PROCESSED / "clean.csv", index=False)
    df["Yield"] = df["Production"] / df["Area"]
    thr = df["Yield"].median()
    log(f"yield median threshold = {thr:.3f}")
    le = LabelEncoder().fit(["Low yield", "High yield"])
    y = le.transform(np.where(df["Yield"] > thr, "High yield", "Low yield"))
    X = df[CLF_NUM + CLF_CAT]
    Xtr, Xte, ytr, yte = split(X, y, stratify=y)
    log(f"classes={list(le.classes_)} balance={np.bincount(y)} train={len(Xtr)} test={len(Xte)}")
    pd.DataFrame(Xtr).assign(Target=le.inverse_transform(ytr)).to_csv(PROCESSED / "clf_train.csv", index=False)
    pd.DataFrame(Xte).assign(Target=le.inverse_transform(yte)).to_csv(PROCESSED / "clf_test.csv", index=False)

    rows, preds, fitted = [], {}, {}
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
    for name, m in models().items():
        pipe = Pipeline([("prep", make_preprocessor(CLF_NUM, CLF_CAT)), ("model", m)])
        t = time.time()
        pipe.fit(Xtr, ytr)
        tt = time.time() - t
        p = pipe.predict(Xte)
        preds[name] = p
        fitted[name] = pipe
        try:
            top3 = roc_auc_score(yte, pipe.predict_proba(Xte)[:, 1])
        except Exception:
            top3 = np.nan
        cvs = cross_val_score(Pipeline([("prep", make_preprocessor(CLF_NUM, CLF_CAT)), ("model", m)]),
                              Xtr, ytr, cv=cv, scoring="accuracy", n_jobs=1)
        rows.append({"Algorithm": name,
                     "Accuracy": accuracy_score(yte, p),
                     "Precision": precision_score(yte, p, average="binary", zero_division=0),
                     "Recall": recall_score(yte, p, average="binary", zero_division=0),
                     "F1": f1_score(yte, p, average="binary", zero_division=0),
                     "F1 (macro)": f1_score(yte, p, average="macro", zero_division=0),
                     "MCC": matthews_corrcoef(yte, p),
                     "Cohen Kappa": cohen_kappa_score(yte, p),
                     "ROC-AUC": top3,
                     "CV Acc (3-fold)": cvs.mean(), "CV Std": cvs.std(),
                     "Train Time (s)": tt})
        print(f"[clf] {name}: acc={rows[-1]['Accuracy']:.4f} f1m={rows[-1]['F1']:.4f} t={tt:.1f}s", flush=True)

    res = pd.DataFrame(rows).sort_values(["F1", "Accuracy"], ascending=False).reset_index(drop=True)
    res.to_csv(TABLES / "classification_results.csv", index=False)
    with open(TABLES / "classification_results.md", "w") as f:
        f.write(res.round(4).to_markdown(index=False))
    print(res.round(4).to_string())

    # ---- graphs ----
    sns.set_theme(style="whitegrid")
    # 1. metric bar chart
    m = res.melt(id_vars="Algorithm", value_vars=["Accuracy", "Precision", "Recall", "F1"])
    plt.figure(figsize=(12, 5.5))
    sns.barplot(data=m, x="Algorithm", y="value", hue="variable")
    plt.xticks(rotation=60, ha="right"); plt.ylabel("Score"); plt.ylim(0, 1.05)
    plt.title("Classification algorithms - test-set metrics"); plt.legend(loc="lower left", ncol=4, fontsize=8)
    plt.tight_layout(); plt.savefig(FIGS / "clf_metric_bars.png", dpi=200); plt.close()
    # 2. metric heatmap
    hm = res.set_index("Algorithm")[["Accuracy", "Precision", "Recall", "F1", "MCC", "Cohen Kappa", "ROC-AUC"]]
    plt.figure(figsize=(9, 6)); sns.heatmap(hm, annot=True, fmt=".3f", cmap="YlGnBu", cbar=False)
    plt.title("Classification metric heatmap"); plt.tight_layout(); plt.savefig(FIGS / "clf_metric_heatmap.png", dpi=200); plt.close()
    # 3. training time
    plt.figure(figsize=(8, 5)); r2 = res.sort_values("Train Time (s)")
    sns.barplot(data=r2, y="Algorithm", x="Train Time (s)", color="steelblue"); plt.xscale("log")
    plt.title("Training time (log scale)"); plt.tight_layout(); plt.savefig(FIGS / "clf_train_time.png", dpi=200); plt.close()
    # 4. confusion matrices (counts) for every model
    names = list(res["Algorithm"])
    cols = 4; rws = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rws, cols, figsize=(4 * cols, 3.6 * rws))
    for ax, n in zip(axes.ravel(), names):
        sns.heatmap(confusion_matrix(yte, preds[n]), annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Low", "High"], yticklabels=["Low", "High"])
        ax.set_title(f"{n}\nacc={accuracy_score(yte, preds[n]):.3f}", fontsize=9); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    for ax in axes.ravel()[len(names):]: ax.axis("off")
    plt.tight_layout(); plt.savefig(FIGS / "clf_confusion_grid.png", dpi=170); plt.close()
    best = names[0]
    plt.figure(figsize=(4.5, 3.8))
    sns.heatmap(confusion_matrix(yte, preds[best]), annot=True, fmt="d", cmap="Blues",
                xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title(f"Confusion matrix - {best}"); plt.xlabel("Predicted"); plt.ylabel("True")
    plt.tight_layout(); plt.savefig(FIGS / "clf_confusion_best.png", dpi=200); plt.close()
    # 5. ROC curves
    plt.figure(figsize=(6, 5))
    for n in names:
        if hasattr(fitted[n], "predict_proba"):
            fpr, tpr, _ = roc_curve(yte, fitted[n].predict_proba(Xte)[:, 1])
            plt.plot(fpr, tpr, label=f"{n} ({res.set_index('Algorithm').loc[n, 'ROC-AUC']:.3f})")
    plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.legend(fontsize=6); plt.title("ROC curves"); plt.tight_layout(); plt.savefig(FIGS / "clf_roc.png", dpi=200); plt.close()
    pd.Series({"best": best}).to_json(TABLES / "best_classifier.json")
    print("BEST CLASSIFIER:", best)


if __name__ == "__main__":
    main()

