"""Step 4b: compare ALL clustering algorithms. Preprocess -> 80/20 split -> fit on train, evaluate on train & test."""
import sys, time, warnings
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, seaborn as sns
from sklearn.cluster import (DBSCAN, AgglomerativeClustering, Birch, KMeans, MiniBatchKMeans, SpectralClustering)
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             normalized_mutual_info_score, silhouette_score, v_measure_score)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from common import *
from clustering_algos import MaximinClustering, SimpleClusterSeeking


def add_yield(df):
    df = df.copy(); df["log_Yield"] = df["log_Production"] - df["log_Area"]; return df


def internal(X, lab):
    ok = lab != -1  # noise excluded from internal scores
    if len(set(lab[ok])) < 2 or ok.sum() < 10:
        return np.nan, np.nan, np.nan
    return silhouette_score(X[ok], lab[ok]), davies_bouldin_score(X[ok], lab[ok]), calinski_harabasz_score(X[ok], lab[ok])


def make_algos(K, best_eps, best_T):
    return {
        "Simple Cluster-Seeking (lab)": SimpleClusterSeeking(best_T),
        "Maximin (lab)": MaximinClustering(K, SEED),
        "DBSCAN": DBSCAN(eps=best_eps, min_samples=10),
        "Hierarchical (Ward)": AgglomerativeClustering(n_clusters=K, linkage="ward"),
        "K-Means (added)": KMeans(K, n_init=10, random_state=SEED),
        "Gaussian Mixture (added)": GaussianMixture(K, random_state=SEED),
    }


def main():
    df = add_yield(load_clean())
    Xdf = df[CLU_COLS]
    Xtr_df, Xte_df, idx_tr, idx_te = split(Xdf, np.arange(len(df)))
    sc = StandardScaler().fit(Xtr_df)            # fitted on TRAIN only
    Xtr, Xte = sc.transform(Xtr_df), sc.transform(Xte_df)
    ref_tr, ref_te = df.iloc[idx_tr], df.iloc[idx_te]   # used ONLY for external validation
    ytr_s, yte_s = ref_tr["Season"].values, ref_te["Season"].values
    pd.DataFrame(Xtr_df).to_csv(PROCESSED / "clu_train.csv", index=False)
    pd.DataFrame(Xte_df).to_csv(PROCESSED / "clu_test.csv", index=False)

    # choose k: elbow + silhouette on train
    ks = range(2, 11); inertia, sil = [], []
    for k in ks:
        km = KMeans(k, n_init=10, random_state=SEED).fit(Xtr)
        inertia.append(km.inertia_); sil.append(silhouette_score(Xtr, km.labels_))
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(ks, inertia, "o-"); ax[0].set_title("Elbow method (K-Means inertia)"); ax[0].set_xlabel("k")
    ax[1].plot(ks, sil, "o-g"); ax[1].set_title("Silhouette vs k"); ax[1].set_xlabel("k")
    plt.tight_layout(); plt.savefig(FIGS / "clu_elbow_silhouette.png", dpi=200); plt.close()
    sil_d = dict(zip(ks, sil))
    K = max(range(3, 9), key=lambda k: sil_d[k])   # k in 3..8 so segments are meaningful
    print("silhouette by k:", {k: round(v, 3) for k, v in sil_d.items()}, "-> chosen k =", K, flush=True)

    # DBSCAN eps selection (grid, best silhouette with >=2 clusters and <=15% noise)
    best_eps, best_s = 1.0, -1
    for eps in np.arange(0.4, 3.01, 0.2):
        l = DBSCAN(eps=eps, min_samples=10).fit_predict(Xtr)
        if len(set(l) - {-1}) >= 2 and (l == -1).mean() <= 0.15:
            s = silhouette_score(Xtr[l != -1], l[l != -1])
            if s > best_s: best_s, best_eps = s, eps
    print("DBSCAN eps =", round(best_eps, 2), flush=True)
    # cluster-seeking threshold: choose T that yields a number of clusters close to K
    best_T = min(np.arange(1.0, 8.0, 0.25), key=lambda T: abs(len(SimpleClusterSeeking(T).fit(Xtr).cluster_centers_) - K))

    algos = make_algos(K, best_eps, best_T)
    rows, labs_tr, labs_te = [], {}, {}
    for name, a in algos.items():
        t = time.time()
        if hasattr(a, "predict"):
            a.fit(Xtr); ltr = a.predict(Xtr); lte = a.predict(Xte)
        else:   # no predict(): assign test points to the label of the nearest training point (1-NN)
            ltr = a.fit_predict(Xtr)
            lte = KNeighborsClassifier(1).fit(Xtr, ltr).predict(Xte)
        tt = time.time() - t
        labs_tr[name], labs_te[name] = ltr, lte
        s1, d1, c1 = internal(Xtr, ltr); s2, d2, c2 = internal(Xte, lte)
        rows.append({"Algorithm": name, "Clusters (train)": len(set(ltr) - {-1}),
                     "Noise % (train)": float((ltr == -1).mean() * 100),
                     "Silhouette (train)": s1, "Silhouette (test)": s2,
                     "Davies-Bouldin (train)": d1, "Davies-Bouldin (test)": d2,
                     "Calinski-Harabasz (train)": c1, "Calinski-Harabasz (test)": c2,
                     "ARI vs Season (test)": adjusted_rand_score(yte_s, lte),
                     "NMI vs Season (test)": normalized_mutual_info_score(yte_s, lte),
                     "V-measure vs Season (test)": v_measure_score(yte_s, lte),
                     "Time (s)": tt})
        print(f"[clu] {name}: k={rows[-1]['Clusters (train)']} sil_test={s2:.3f} t={tt:.1f}s", flush=True)
    res = pd.DataFrame(rows)
    # rank: silhouette(test) high, DB(test) low
    res["Rank score"] = res["Silhouette (test)"].rank(ascending=False) + res["Davies-Bouldin (test)"].rank() \
        + res["Calinski-Harabasz (test)"].rank(ascending=False)
    # a useful segmentation needs >=3 clusters, <=5% noise and no cluster holding >90% of the points
    big = [float(np.bincount(labs_tr[n][labs_tr[n] != -1]).max() / len(labs_tr[n])) if (labs_tr[n] != -1).any() else 1.0 for n in res["Algorithm"]]
    res["Largest cluster share"] = big
    res["Valid segmentation"] = (res["Clusters (train)"] >= 3) & (res["Noise % (train)"] <= 5) & (res["Largest cluster share"] <= 0.9)
    res = res.sort_values(["Valid segmentation", "Rank score"], ascending=[False, True]).reset_index(drop=True)
    res.to_csv(TABLES / "clustering_results.csv", index=False)
    open(TABLES / "clustering_results.md", "w").write(res.round(3).to_markdown(index=False))
    print(res.round(3).to_string())

    # graphs
    plt.figure(figsize=(8.5, 5))
    m = res.melt(id_vars="Algorithm", value_vars=["Silhouette (train)", "Silhouette (test)"])
    sns.barplot(data=m, y="Algorithm", x="value", hue="variable"); plt.title("Silhouette score (higher is better)")
    plt.tight_layout(); plt.savefig(FIGS / "clu_silhouette_bars.png", dpi=200); plt.close()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.barplot(data=res, y="Algorithm", x="Davies-Bouldin (test)", color="indianred", ax=ax[0]); ax[0].set_title("Davies-Bouldin (lower is better)")
    sns.barplot(data=res, y="Algorithm", x="Calinski-Harabasz (test)", color="seagreen", ax=ax[1]); ax[1].set_title("Calinski-Harabasz (higher is better)"); ax[1].set_yticklabels([])
    plt.tight_layout(); plt.savefig(FIGS / "clu_db_ch_bars.png", dpi=200); plt.close()
    pca = PCA(2, random_state=SEED).fit(Xtr); P = pca.transform(Xte)
    names = list(algos)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, n in zip(axes.ravel(), names):
        ax.scatter(P[:, 0], P[:, 1], c=labs_te[n], cmap="tab10", s=6)
        ax.set_title(n, fontsize=10); ax.set_xticks([]); ax.set_yticks([])
    plt.suptitle("Test-set clusters in PCA space"); plt.tight_layout(); plt.savefig(FIGS / "clu_pca_grid.png", dpi=170); plt.close()
    best = res["Algorithm"][0]
    fig, ax = plt.subplots(figsize=(6, 5))
    sc_ = ax.scatter(P[:, 0], P[:, 1], c=labs_te[best], cmap="tab10", s=10)
    ax.set_title(f"Best: {best} (test, PCA)"); ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    plt.tight_layout(); plt.savefig(FIGS / "clu_best_pca.png", dpi=200); plt.close()
    # profile of best clusters (train) - interpretation
    prof = Xtr_df.copy(); prof["Cluster"] = labs_tr[best]
    prof = prof.groupby("Cluster").mean().round(2); prof["Size"] = pd.Series(labs_tr[best]).value_counts().sort_index().values
    prof.to_csv(TABLES / "cluster_profiles_best.csv"); print(prof.to_string())
    plt.figure(figsize=(9, 4)); sns.heatmap((prof.drop(columns="Size") - prof.drop(columns="Size").mean()) / prof.drop(columns="Size").std(),
                                           annot=prof.drop(columns="Size"), fmt=".1f", cmap="RdBu_r", center=0)
    plt.title(f"Cluster profiles - {best} (colour = z-score, text = mean)"); plt.tight_layout(); plt.savefig(FIGS / "clu_profiles.png", dpi=200); plt.close()
    pd.Series({"best": best, "k": int(K), "eps": float(best_eps), "T": float(best_T)}).to_json(TABLES / "best_clusterer.json")
    print("BEST CLUSTERER:", best, "k=", K)


if __name__ == "__main__":
    main()
