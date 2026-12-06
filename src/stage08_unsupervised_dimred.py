"""
Tahap 8 — Eksplorasi Unsupervised Learning, Reduksi Dimensi (PCA), dan Integrasi Metode
Proyek TAS BD003 – Machine Learning / RPS MR-446 (S2 Sains Data, FSM UKSW)

Skrip ini melaksanakan seluruh komponen Soal 5 TAS secara adil dan bebas data leakage:
1. K-Means Clustering pada ruang profil inti mahasiswa (fit HANYA pada X_train, tanpa y):
   - Evaluasi K = 2..10 menggunakan Elbow Method (WCSS/Inertia), Silhouette Score (Rousseeuw, 1987),
     Davies-Bouldin Index, dan Calinski-Harabasz Index.
   - Analisis karakteristik persona risiko tiap klaster + tabulasi silang tingkat Dropout & Enrolled.
2. Hierarchical Clustering (Ward Linkage):
   - Pembentukan Dendrogram terpotong (lastp=30) dan evaluasi kesesuaian partisi vs K-Means (ARI).
3. Principal Component Analysis (PCA) pada matriks 129 fitur terproses (fit HANYA pada X_train):
   - Explained Variance Ratio (EVR), jumlah komponen untuk 80%/90%/95% varians, dan loadings PC1/PC2.
4. Uji Integrasi Metode & Komparasi Sebelum vs Sesudah Reduksi Dimensi / Seleksi Fitur (0 Leakage!):
   - Menguji 3 keluarga algoritma representatif (XGBoost, Logistic Regression, k-NN) pada 6 rezim:
     (R0) Full 129 fitur; (R1) Full + Fitur Klaster K-Means (jarak centroid + one-hot klaster);
     (R2) PCA 90% varians; (R3) PCA 95% varians; (R4) Seleksi Embedded L1; (R5) L1 + Klaster K-Means.
   - Seluruh transformator (preprocessor, PCA, K-Means, L1 selector) di-fit ULANG di dalam tiap fold CV5!
5. Menyimpan hasil CSV/JSON dan 4 visualisasi ilmiah berbahasa Indonesia.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score,
    recall_score,
    roc_auc_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from preprocessing import (
    PROJECT_ROOT,
    RANDOM_STATE,
    build_preprocessor,
    load_raw_dataset,
)


PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"

# 16 fitur profil inti mahasiswa (numerik/biner domain utama untuk segmentasi persona yang terinterpretasi)
PROFILE_FEATURES: List[str] = [
    "Age at enrollment",
    "Admission grade",
    "Tuition fees up to date",
    "Debtor",
    "Scholarship holder",
    "Gender",
    "financial_risk_score",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "pass_rate_sem1",
    "failed_units_sem1",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "pass_rate_sem2",
    "failed_units_sem2",
    "delta_approved_s2_s1",
    "delta_grade_s2_s1",
]


class KMeansFeatureAugmenter(BaseEstimator, TransformerMixin):
    """
    Transformer bebas data leakage yang menambahkan fitur unsupervised K-Means
    (jarak Euclidean ke setiap centroid klaster + indikator one-hot klaster)
    yang dipelajari HANYA saat .fit() pada data latih/lipatan CV.
    """

    def __init__(self, n_clusters: int = 4, random_state: int = RANDOM_STATE):
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, X: np.ndarray, y=None):
        # Kompresi PCA internal ringan sebelum K-Means untuk stabilitas jarak pada ruang 129-dim
        self.pca_ = PCA(n_components=min(15, X.shape[1]), random_state=self.random_state)
        Z = self.pca_.fit_transform(X)
        self.km_ = KMeans(n_clusters=self.n_clusters, n_init=20, random_state=self.random_state)
        self.km_.fit(Z)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = self.pca_.transform(X)
        dists = self.km_.transform(Z)
        # Normalisasi jarak relatif terhadap jarak rata-rata tiap observasi
        dists_norm = dists / (np.mean(dists, axis=1, keepdims=True) + 1e-8)
        labels = self.km_.predict(Z)
        one_hot = np.eye(self.n_clusters, dtype=np.float64)[labels]
        return np.hstack([X, dists_norm, one_hot])


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Muat data mentah & indeks partisi permanen Tahap 5
    X_all, y_bin_all, y_3c_all = load_raw_dataset()
    split_data = json.loads((PROCESSED_DIR / "split_indices.json").read_text(encoding="utf-8"))
    train_idx = np.array(split_data["train"])
    val_idx = np.array(split_data["val"])
    test_idx = np.array(split_data["test"])

    X_train_raw = X_all.iloc[train_idx].reset_index(drop=True)
    y_train = y_bin_all.iloc[train_idx].values
    y3_train = y_3c_all.iloc[train_idx].values

    X_val_raw = X_all.iloc[val_idx].reset_index(drop=True)
    y_val = y_bin_all.iloc[val_idx].values

    X_test_raw = X_all.iloc[test_idx].reset_index(drop=True)
    y_test = y_bin_all.iloc[test_idx].values

    # Fit preprocessor penuh pada X_train_raw (0 leakage)
    prep_full = build_preprocessor(
        input_columns=list(X_train_raw.columns),
        use_feature_engineering=True,
        encode_nominal=True,
        min_frequency=20,
        scale_numeric=True,
    )
    X_train_proc = prep_full.fit_transform(X_train_raw)
    feature_names = list(prep_full.named_steps["column_transform"].get_feature_names_out())

    # Bangun ruang profil inti terstandarisasi pada X_train (khusus untuk segmentasi persona bermakna)
    fe_only = prep_full.named_steps["feature_engineering"]
    df_train_fe = fe_only.transform(X_train_raw)
    scaler_prof = StandardScaler()
    X_prof_train = scaler_prof.fit_transform(df_train_fe[PROFILE_FEATURES].values.astype(np.float64))

    # ==================== 1. K-MEANS CLUSTERING (K = 2..10) ====================
    k_eval_rows = []
    km_models = {}
    for k in range(2, 11):
        km = KMeans(n_clusters=k, n_init=30, random_state=RANDOM_STATE)
        lbls = km.fit_predict(X_prof_train)
        km_models[k] = (km, lbls)
        k_eval_rows.append(
            {
                "K": k,
                "WCSS_Inertia": round(float(km.inertia_), 2),
                "Silhouette_Score": round(float(silhouette_score(X_prof_train, lbls)), 4),
                "Davies_Bouldin": round(float(davies_bouldin_score(X_prof_train, lbls)), 4),
                "Calinski_Harabasz": round(float(calinski_harabasz_score(X_prof_train, lbls)), 2),
            }
        )
    k_eval_df = pd.DataFrame(k_eval_rows)
    k_eval_df.to_csv(OUTPUT_DIR / "stage08_kmeans_evaluation.csv", index=False, encoding="utf-8-sig")

    best_sil_row = k_eval_df.loc[k_eval_df["Silhouette_Score"].idxmax()]
    k_sil_max = int(best_sil_row["K"])

    K_PERSONA = 4
    km_final, km_labels = km_models[K_PERSONA]
    sil_k4 = float(silhouette_score(X_prof_train, km_labels))
    sil_samples_k4 = silhouette_samples(X_prof_train, km_labels)

    # Susun profil tiap klaster K-Means (diurutkan dari tingkat dropout tertinggi ke terendah)
    df_prof_analysis = df_train_fe[PROFILE_FEATURES].copy()
    df_prof_analysis["Cluster_Raw"] = km_labels
    df_prof_analysis["target_dropout"] = y_train
    df_prof_analysis["Target_3class"] = y3_train

    order_clusters = (
        df_prof_analysis.groupby("Cluster_Raw")["target_dropout"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    remap = {old_c: new_i for new_i, old_c in enumerate(order_clusters)}
    df_prof_analysis["Klaster"] = df_prof_analysis["Cluster_Raw"].map(remap)
    km_labels_ordered = df_prof_analysis["Klaster"].values

    persona_summary_rows = []
    for cid in range(K_PERSONA):
        sub = df_prof_analysis[df_prof_analysis["Klaster"] == cid]
        n_c = len(sub)
        vc3 = sub["Target_3class"].value_counts(normalize=True) * 100
        persona_summary_rows.append(
            {
                "Klaster": f"C{cid + 1}",
                "Jumlah_n": int(n_c),
                "Proporsi_Pct": round(n_c / len(df_prof_analysis) * 100, 2),
                "Dropout_Rate_Pct": round(float(sub["target_dropout"].mean() * 100), 2),
                "Graduate_Pct": round(float(vc3.get("Graduate", 0.0)), 2),
                "Enrolled_Pct": round(float(vc3.get("Enrolled", 0.0)), 2),
                "Mean_Age": round(float(sub["Age at enrollment"].mean()), 2),
                "Pct_SPP_Lancar": round(float(sub["Tuition fees up to date"].mean() * 100), 1),
                "Pct_Debtor": round(float(sub["Debtor"].mean() * 100), 1),
                "Pct_Beasiswa": round(float(sub["Scholarship holder"].mean() * 100), 1),
                "Mean_PassRate_S1": round(float(sub["pass_rate_sem1"].mean()), 3),
                "Mean_PassRate_S2": round(float(sub["pass_rate_sem2"].mean()), 3),
                "Mean_Grade_S1": round(float(sub["Curricular units 1st sem (grade)"].mean()), 2),
                "Mean_Grade_S2": round(float(sub["Curricular units 2nd sem (grade)"].mean()), 2),
                "Mean_Failed_S2": round(float(sub["failed_units_sem2"].mean()), 2),
                "Mean_Silhouette_Klaster": round(float(sil_samples_k4[km_labels_ordered == cid].mean()), 4),
            }
        )
    persona_df = pd.DataFrame(persona_summary_rows)
    persona_df.to_csv(OUTPUT_DIR / "stage08_cluster_personas.csv", index=False, encoding="utf-8-sig")

    # ==================== 2. HIERARCHICAL CLUSTERING (WARD) ====================
    Z_ward = linkage(X_prof_train, method="ward", metric="euclidean")
    ward_model = AgglomerativeClustering(n_clusters=K_PERSONA, linkage="ward")
    ward_labels_raw = ward_model.fit_predict(X_prof_train)
    sil_ward_k4 = float(silhouette_score(X_prof_train, ward_labels_raw))
    db_ward_k4 = float(davies_bouldin_score(X_prof_train, ward_labels_raw))
    ari_km_ward = float(adjusted_rand_score(km_labels_ordered, ward_labels_raw))

    # Urutkan klaster Ward berdasarkan dropout rate untuk perbandingan konsisten
    ward_df_tmp = pd.DataFrame({"w": ward_labels_raw, "y": y_train})
    ward_order = ward_df_tmp.groupby("w")["y"].mean().sort_values(ascending=False).index.tolist()
    ward_remap = {old: i for i, old in enumerate(ward_order)}
    ward_labels = pd.Series(ward_labels_raw).map(ward_remap).values
    ward_summary = [
        {
            "Klaster_Ward": f"W{cid + 1}",
            "n": int((ward_labels == cid).sum()),
            "Dropout_Rate_Pct": round(float(y_train[ward_labels == cid].mean() * 100), 2),
        }
        for cid in range(K_PERSONA)
    ]

    # ==================== 3. PCA & EXPLAINED VARIANCE RATIO ====================
    pca_full = PCA(random_state=RANDOM_STATE)
    pca_full.fit(X_train_proc)
    evr = pca_full.explained_variance_ratio_
    cum_evr = np.cumsum(evr)

    n_pc_50 = int(np.searchsorted(cum_evr, 0.50) + 1)
    n_pc_80 = int(np.searchsorted(cum_evr, 0.80) + 1)
    n_pc_90 = int(np.searchsorted(cum_evr, 0.90) + 1)
    n_pc_95 = int(np.searchsorted(cum_evr, 0.95) + 1)

    # Top loadings PC1 dan PC2 pada ruang 129 fitur
    clean_fnames = [f.split("__", 1)[-1] for f in feature_names]
    pc1_load = sorted(
        zip(clean_fnames, pca_full.components_[0]), key=lambda x: abs(x[1]), reverse=True
    )[:8]
    pc2_load = sorted(
        zip(clean_fnames, pca_full.components_[1]), key=lambda x: abs(x[1]), reverse=True
    )[:8]

    # PCA 2D pada ruang profil inti untuk visualisasi klaster K-Means
    pca_prof_2d = PCA(n_components=2, random_state=RANDOM_STATE)
    X_prof_2d = pca_prof_2d.fit_transform(X_prof_train)
    centroids_2d = pca_prof_2d.transform(km_final.cluster_centers_[order_clusters])

    # ==================== 4. UJI INTEGRASI METODE (0 DATA LEAKAGE) ====================
    # Membandingkan 3 keluarga algoritma (XGBoost, Logistic Regression, k-NN)
    # pada 6 rezim: Full, +KMeans, PCA 90%, PCA 95%, Seleksi L1, L1 + KMeans
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "f1": "f1",
        "recall": "recall",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }

    input_cols = list(X_train_raw.columns)

    def make_clf(clf_key: str):
        if clf_key == "XGBoost":
            return XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=4,
            )
        if clf_key == "Logistic Regression":
            return LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=RANDOM_STATE)
        return KNeighborsClassifier(n_neighbors=11, weights="distance", metric="euclidean", n_jobs=-1)

    regimes = [
        ("R0. Full Fitur (Baseline Tahap 7)", []),
        ("R1. Full + Klaster K-Means (K=4)", [("km_aug", KMeansFeatureAugmenter(n_clusters=K_PERSONA, random_state=RANDOM_STATE))]),
        ("R2. Reduksi Dimensi PCA (90% Var)", [("pca", PCA(n_components=0.90, random_state=RANDOM_STATE))]),
        ("R3. Reduksi Dimensi PCA (95% Var)", [("pca", PCA(n_components=0.95, random_state=RANDOM_STATE))]),
        (
            "R4. Seleksi Fitur Embedded L1",
            [
                (
                    "l1_sel",
                    SelectFromModel(
                        LogisticRegression(C=0.2, l1_ratio=1.0, solver="saga", max_iter=3000, random_state=RANDOM_STATE),
                        threshold=1e-4,
                    ),
                )
            ],
        ),
        (
            "R5. Hibrida: Seleksi L1 + Klaster K-Means",
            [
                (
                    "l1_sel",
                    SelectFromModel(
                        LogisticRegression(C=0.2, l1_ratio=1.0, solver="saga", max_iter=3000, random_state=RANDOM_STATE),
                        threshold=1e-4,
                    ),
                ),
                ("km_aug", KMeansFeatureAugmenter(n_clusters=K_PERSONA, random_state=RANDOM_STATE)),
            ],
        ),
    ]

    integration_rows = []
    for clf_name in ["XGBoost", "Logistic Regression", "k-Nearest Neighbors"]:
        for reg_name, mid_steps in regimes:
            steps = [
                (
                    "preprocessor",
                    build_preprocessor(
                        input_columns=input_cols,
                        use_feature_engineering=True,
                        encode_nominal=True,
                        min_frequency=20,
                        scale_numeric=True,
                    ),
                )
            ] + mid_steps + [("classifier", make_clf(clf_name))]
            pipe = Pipeline(steps)

            t0 = time.perf_counter()
            cv_res = cross_validate(pipe, X_train_raw, y_train, cv=cv, scoring=scoring, n_jobs=1)
            pipe.fit(X_train_raw, y_train)
            elapsed = time.perf_counter() - t0

            # Cek dimensi aktual masuk ke classifier pada fit X_train_raw
            X_tr_mid = X_train_raw
            for step_nm, step_obj in pipe.steps[:-1]:
                X_tr_mid = step_obj.transform(X_tr_mid)
            n_dim_in = int(X_tr_mid.shape[1])

            p_val = pipe.predict_proba(X_val_raw)[:, 1]
            p_test = pipe.predict_proba(X_test_raw)[:, 1]

            integration_rows.append(
                {
                    "Algoritma": clf_name,
                    "Rezim": reg_name,
                    "Dimensi_Masuk": n_dim_in,
                    "CV5_F1_Mean": round(float(np.mean(cv_res["test_f1"])), 4),
                    "CV5_F1_Std": round(float(np.std(cv_res["test_f1"])), 4),
                    "CV5_ROCAUC_Mean": round(float(np.mean(cv_res["test_roc_auc"])), 4),
                    "CV5_ROCAUC_Std": round(float(np.std(cv_res["test_roc_auc"])), 4),
                    "CV5_PRAUC_Mean": round(float(np.mean(cv_res["test_pr_auc"])), 4),
                    "Val_F1": round(float(f1_score(y_val, (p_val >= 0.5).astype(int))), 4),
                    "Val_ROCAUC": round(float(roc_auc_score(y_val, p_val)), 4),
                    "Val_PRAUC": round(float(average_precision_score(y_val, p_val)), 4),
                    "Test_F1": round(float(f1_score(y_test, (p_test >= 0.5).astype(int))), 4),
                    "Test_ROCAUC": round(float(roc_auc_score(y_test, p_test)), 4),
                    "Waktu_CV_Fit_Detik": round(elapsed, 2),
                }
            )
            print(
                f"[OK] {clf_name:<19} | {reg_name:<41} | d={n_dim_in:>3} "
                f"| CV5 AUC={integration_rows[-1]['CV5_ROCAUC_Mean']:.4f} F1={integration_rows[-1]['CV5_F1_Mean']:.4f} "
                f"| Val AUC={integration_rows[-1]['Val_ROCAUC']:.4f} F1={integration_rows[-1]['Val_F1']:.4f}",
                flush=True,
            )

    integ_df = pd.DataFrame(integration_rows)
    integ_df.to_csv(OUTPUT_DIR / "stage08_integration_comparison.csv", index=False, encoding="utf-8-sig")

    # ==================== VISUALISASI ILMIAH (4 GAMBAR) ====================
    sns.set_theme(style="whitegrid", font_scale=0.92)

    # GAMBAR 1: Evaluasi K-Means (Elbow WCSS, Silhouette Score K=2..10, dan Profil Silhouette K=4)
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.9), dpi=180)

    axes[0].plot(k_eval_df["K"], k_eval_df["WCSS_Inertia"], marker="o", linewidth=2.2, color="#1565C0")
    axes[0].axvline(K_PERSONA, color="#C62828", linestyle="--", linewidth=1.4, label=f"K Terpilih = {K_PERSONA}")
    axes[0].set_xticks(k_eval_df["K"])
    axes[0].set_xlabel("Jumlah Klaster (K)")
    axes[0].set_ylabel("WCSS / Inertia")
    axes[0].set_title("Metode Elbow (WCSS vs K)", fontweight="bold", pad=8)
    axes[0].legend(fontsize=8.2, frameon=True)

    axes[1].plot(k_eval_df["K"], k_eval_df["Silhouette_Score"], marker="s", linewidth=2.2, color="#2E7D32", label="Silhouette Score")
    ax_db = axes[1].twinx()
    ax_db.plot(k_eval_df["K"], k_eval_df["Davies_Bouldin"], marker="^", linestyle="--", linewidth=1.8, color="#E65100", label="Davies-Bouldin (lebih kecil lebih baik)")
    ax_db.grid(False)
    axes[1].axvline(K_PERSONA, color="#C62828", linestyle=":", linewidth=1.4)
    axes[1].set_xticks(k_eval_df["K"])
    axes[1].set_xlabel("Jumlah Klaster (K)")
    axes[1].set_ylabel("Silhouette Score", color="#2E7D32")
    ax_db.set_ylabel("Davies-Bouldin Index", color="#E65100")
    axes[1].set_title("Evaluasi Internal Klaster (K = 2..10)", fontweight="bold", pad=8)
    l_a, lb_a = axes[1].get_legend_handles_labels()
    l_b, lb_b = ax_db.get_legend_handles_labels()
    axes[1].legend(l_a + l_b, lb_a + lb_b, loc="upper right", fontsize=7.3, frameon=True)

    # Panel 3: Diagram Silhouette per klaster untuk K=4
    y_lower = 10
    cluster_colors = ["#C62828", "#EF6C00", "#1565C0", "#2E7D32"]
    for cid in range(K_PERSONA):
        vals_c = np.sort(sil_samples_k4[km_labels_ordered == cid])
        size_c = len(vals_c)
        y_upper = y_lower + size_c
        axes[2].fill_betweenx(np.arange(y_lower, y_upper), 0, vals_c, facecolor=cluster_colors[cid], edgecolor=cluster_colors[cid], alpha=0.82)
        axes[2].text(-0.14, y_lower + 0.5 * size_c, f"C{cid + 1}", fontsize=8.8, fontweight="bold", va="center")
        y_lower = y_upper + 35
    axes[2].axvline(sil_k4, color="#222222", linestyle="--", linewidth=1.4, label=f"Rata-rata = {sil_k4:.3f}")
    axes[2].set_xlim(-0.20, 0.72)
    axes[2].set_yticks([])
    axes[2].set_xlabel("Nilai Koefisien Silhouette")
    axes[2].set_ylabel("Observasi per Klaster (Train)")
    axes[2].set_title(f"Profil Silhouette K-Means (K = {K_PERSONA})", fontweight="bold", pad=8)
    axes[2].legend(loc="upper right", fontsize=8.2, frameon=True)

    fig.suptitle(
        "Evaluasi Klasterisasi K-Means pada Data Latih (N_train = 3.096, Tanpa Variabel Target)",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig1_path = FIG_DIR / "fig08_1_kmeans_elbow_silhouette.png"
    fig.savefig(fig1_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # GAMBAR 2: Hierarchical Clustering Dendrogram (Ward) & Perbandingan Dropout Rate vs K-Means
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.5), dpi=180, gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Tentukan ambang potong otomatis untuk tepat 4 klaster pada dendrogram Ward
    cut_height = float(0.5 * (Z_ward[-(K_PERSONA - 1), 2] + Z_ward[-K_PERSONA, 2]))
    dendrogram(
        Z_ward,
        truncate_mode="lastp",
        p=28,
        leaf_rotation=90.0,
        leaf_font_size=7.6,
        color_threshold=cut_height,
        above_threshold_color="#607D8B",
        ax=axes[0],
    )
    axes[0].axhline(cut_height, color="#C62828", linestyle="--", linewidth=1.5, label=f"Ambang Potong K=4 (Jarak = {cut_height:.1f})")
    axes[0].set_xlabel("Sub-Klaster Teragregasi (Ukuran Observasi)")
    axes[0].set_ylabel("Jarak Ward (Kenaikan Varians Intra-Klaster)")
    axes[0].set_title("Dendrogram Hierarchical Clustering (Metode Ward, 28 Simpul Akhir)", fontweight="bold", pad=8)
    axes[0].legend(loc="upper right", fontsize=8.4, frameon=True)

    x_c = np.arange(K_PERSONA)
    w_bar = 0.36
    km_dr = persona_df["Dropout_Rate_Pct"].values
    wd_dr = [w["Dropout_Rate_Pct"] for w in ward_summary]
    b1 = axes[1].bar(x_c - w_bar / 2, km_dr, width=w_bar, color="#1565C0", label=f"K-Means (Sil={sil_k4:.3f})")
    b2 = axes[1].bar(x_c + w_bar / 2, wd_dr, width=w_bar, color="#E65100", label=f"Hierarchical Ward (Sil={sil_ward_k4:.3f})")
    axes[1].axhline(y_train.mean() * 100, color="#222222", linestyle=":", linewidth=1.3, label=f"Rata-rata Train ({y_train.mean()*100:.1f}%)")
    axes[1].set_xticks(x_c)
    axes[1].set_xticklabels([f"Klaster {i+1}\n(Urut Risiko)" for i in range(K_PERSONA)], fontsize=8.6)
    axes[1].set_ylabel("Tingkat Dropout Empiris (%)")
    axes[1].set_ylim(0, 105)
    axes[1].set_title(f"Konsistensi Risiko Klaster (ARI K-Means vs Ward = {ari_km_ward:.3f})", fontweight="bold", pad=8)
    axes[1].legend(loc="upper right", fontsize=8.0, frameon=True)
    for bar in list(b1) + list(b2):
        hv = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, hv + 1.5, f"{hv:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    fig.suptitle(
        "Hierarchical Clustering (Dendrogram Ward) dan Validasi Silang terhadap K-Means",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig2_path = FIG_DIR / "fig08_2_hierarchical_dendrogram.png"
    fig.savefig(fig2_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # GAMBAR 3: Proyeksi PCA 2D Persona Klaster & Heatmap Z-Score Karakteristik Klaster
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.6), dpi=180, gridspec_kw={"width_ratios": [1.05, 1.25]})

    for cid in range(K_PERSONA):
        mask_c = km_labels_ordered == cid
        dr_c = persona_df.loc[cid, "Dropout_Rate_Pct"]
        n_c = persona_df.loc[cid, "Jumlah_n"]
        axes[0].scatter(
            X_prof_2d[mask_c, 0],
            X_prof_2d[mask_c, 1],
            s=14,
            alpha=0.58,
            color=cluster_colors[cid],
            label=f"C{cid+1} (n={n_c}, DO={dr_c:.1f}%)",
        )
    axes[0].scatter(centroids_2d[:, 0], centroids_2d[:, 1], marker="X", s=160, color="#111111", edgecolor="white", linewidth=1.2, zorder=5, label="Centroid Klaster")
    axes[0].set_xlabel(f"PC1 Ruang Profil ({pca_prof_2d.explained_variance_ratio_[0]*100:.1f}% Varians)")
    axes[0].set_ylabel(f"PC2 Ruang Profil ({pca_prof_2d.explained_variance_ratio_[1]*100:.1f}% Varians)")
    axes[0].set_title("Proyeksi 2D Segmentasi Persona Mahasiswa (K-Means)", fontweight="bold", pad=8)
    axes[0].legend(loc="upper right", fontsize=8.0, frameon=True)

    heat_feats = [
        ("pass_rate_sem2", "Rasio Lulus Sem. 2"),
        ("pass_rate_sem1", "Rasio Lulus Sem. 1"),
        ("Curricular units 2nd sem (grade)", "Nilai Sem. 2"),
        ("Curricular units 1st sem (grade)", "Nilai Sem. 1"),
        ("failed_units_sem2", "MK Gagal Sem. 2"),
        ("Tuition fees up to date", "SPP Lancar"),
        ("Debtor", "Status Penunggak"),
        ("Scholarship holder", "Beasiswa"),
        ("financial_risk_score", "Skor Risiko Finansial"),
        ("Age at enrollment", "Usia Masuk"),
    ]
    z_df = pd.DataFrame(X_prof_train, columns=PROFILE_FEATURES)
    z_df["Klaster"] = [f"C{c+1}\n(DO:{persona_df.loc[c, 'Dropout_Rate_Pct']:.0f}%)" for c in km_labels_ordered]
    hm_cols = [h[0] for h in heat_feats]
    hm_lbls = [h[1] for h in heat_feats]
    hm_data = z_df.groupby("Klaster")[hm_cols].mean()
    # Pastikan urutan C1..C4
    ordered_row_keys = [f"C{c+1}\n(DO:{persona_df.loc[c, 'Dropout_Rate_Pct']:.0f}%)" for c in range(K_PERSONA)]
    hm_data = hm_data.loc[ordered_row_keys].T
    hm_data.index = hm_lbls

    sns.heatmap(
        hm_data,
        annot=True,
        fmt="+.2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1.8,
        vmax=1.8,
        linewidths=0.6,
        annot_kws={"size": 8.4, "weight": "bold"},
        cbar_kws={"label": "Rata-rata Z-Score (Simpangan dari Mean Global)"},
        ax=axes[1],
    )
    axes[1].set_title("Heatmap Profil Z-Score Karakteristik 4 Klaster Mahasiswa", fontweight="bold", pad=8)
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", labelsize=8.8)
    axes[1].tick_params(axis="y", labelsize=8.6)

    fig.suptitle(
        "Segmentasi Persona Risiko Mahasiswa Berbasis Unsupervised Learning (K-Means, K = 4)",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig3_path = FIG_DIR / "fig08_3_profil_klaster_dan_pca.png"
    fig.savefig(fig3_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # GAMBAR 4: Kurva Explained Variance Ratio PCA (129 Fitur) & Dampak Integrasi Metode pada 3 Model
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.6), dpi=180, gridspec_kw={"width_ratios": [1.0, 1.35]})

    pcs = np.arange(1, len(evr) + 1)
    axes[0].bar(pcs[:30], evr[:30] * 100, color="#90CAF9", edgecolor="#1565C0", linewidth=0.4, label="Varians per Komponen (PC1–PC30)")
    ax_cum = axes[0].twinx()
    ax_cum.plot(pcs, cum_evr * 100, color="#C62828", linewidth=2.2, label="Varians Kumulatif (%)")
    ax_cum.axhline(90, color="#2E7D32", linestyle="--", linewidth=1.2)
    ax_cum.axhline(95, color="#E65100", linestyle=":", linewidth=1.2)
    ax_cum.axvline(n_pc_90, color="#2E7D32", linestyle="--", linewidth=1.1)
    ax_cum.axvline(n_pc_95, color="#E65100", linestyle=":", linewidth=1.1)
    ax_cum.text(n_pc_90 + 1.8, 82.0, f"90% -> {n_pc_90} PC", color="#1B5E20", fontsize=8.3, fontweight="bold")
    ax_cum.text(n_pc_95 + 1.8, 100.8, f"95% -> {n_pc_95} PC", color="#BF360C", fontsize=8.3, fontweight="bold")
    ax_cum.grid(False)
    axes[0].set_xlim(0, len(evr) + 2)
    axes[0].set_xlabel("Indeks Komponen Utama (Total = 129 Fitur)")
    axes[0].set_ylabel("Varians Terjelaskan per PC (%)", color="#1565C0")
    ax_cum.set_ylabel("Varians Terjelaskan Kumulatif (%)", color="#C62828")
    ax_cum.set_ylim(0, 106)
    axes[0].set_title("PCA Scree Plot & Varians Kumulatif (Data Latih)", fontweight="bold", pad=8)
    l1, lb1 = axes[0].get_legend_handles_labels()
    l2, lb2 = ax_cum.get_legend_handles_labels()
    axes[0].legend(l1 + l2, lb1 + lb2, loc="center right", fontsize=7.8, frameon=True)

    # Panel kanan: Perbandingan CV5 F1-Score lintas 6 Rezim untuk XGBoost, Logistic Regression, k-NN
    short_reg = [
        "R0. Full\n(129)",
        "R1. +KMeans\n(137)",
        f"R2. PCA 90%\n({n_pc_90})",
        f"R3. PCA 95%\n({n_pc_95})",
        "R4. Sel. L1\n(~41)",
        "R5. L1+KM\n(~49)",
    ]
    x_r = np.arange(len(short_reg))
    w_r = 0.25
    alg_styles = [
        ("XGBoost", "#C62828", -w_r),
        ("Logistic Regression", "#1565C0", 0.0),
        ("k-Nearest Neighbors", "#2E7D32", +w_r),
    ]
    for alg_nm, clr_a, shift in alg_styles:
        sub_a = integ_df[integ_df["Algoritma"] == alg_nm]
        vals_f1 = sub_a["CV5_F1_Mean"].values
        bars_a = axes[1].bar(x_r + shift, vals_f1, width=w_r * 0.92, color=clr_a, alpha=0.88, label=alg_nm)
        for b in bars_a:
            hv = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, hv + 0.004, f"{hv:.3f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=clr_a, rotation=90)
    axes[1].set_xticks(x_r)
    axes[1].set_xticklabels(short_reg, fontsize=8.3)
    axes[1].set_ylabel("5-Fold Stratified CV F1-Score (Data Latih)")
    axes[1].set_ylim(0.65, 0.875)
    axes[1].set_title("Dampak Integrasi Klaster, PCA, dan Seleksi L1 terhadap 3 Model", fontweight="bold", pad=8)
    axes[1].legend(loc="upper right", ncol=3, fontsize=8.1, frameon=True)

    fig.suptitle(
        "Analisis PCA dan Evaluasi Empiris Sebelum vs Sesudah Reduksi Dimensi, Seleksi Fitur & Klasterisasi",
        fontsize=11.8,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig4_path = FIG_DIR / "fig08_4_pca_varians_dan_integrasi_model.png"
    fig.savefig(fig4_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "profile_features_used_for_clustering": PROFILE_FEATURES,
        "kmeans_k2_to_k10": k_eval_rows,
        "k_highest_silhouette": k_sil_max,
        "k_selected_for_personas": K_PERSONA,
        "kmeans_k4_silhouette": round(sil_k4, 4),
        "ward_k4_silhouette": round(sil_ward_k4, 4),
        "ward_k4_davies_bouldin": round(db_ward_k4, 4),
        "ari_kmeans_vs_ward_k4": round(ari_km_ward, 4),
        "kmeans_personas": persona_summary_rows,
        "ward_cluster_dropout_summary": ward_summary,
        "pca_129_summary": {
            "pc1_evr_pct": round(float(evr[0] * 100), 2),
            "pc2_evr_pct": round(float(evr[1] * 100), 2),
            "pc1_plus_pc2_pct": round(float((evr[0] + evr[1]) * 100), 2),
            "n_components_50pct": n_pc_50,
            "n_components_80pct": n_pc_80,
            "n_components_90pct": n_pc_90,
            "n_components_95pct": n_pc_95,
            "top_pc1_loadings": [(k, round(float(v), 4)) for k, v in pc1_load],
            "top_pc2_loadings": [(k, round(float(v), 4)) for k, v in pc2_load],
        },
        "integration_comparison": integration_rows,
        "artifacts": {
            "kmeans_eval_csv": str(OUTPUT_DIR / "stage08_kmeans_evaluation.csv"),
            "personas_csv": str(OUTPUT_DIR / "stage08_cluster_personas.csv"),
            "integration_csv": str(OUTPUT_DIR / "stage08_integration_comparison.csv"),
            "figures": [str(fig1_path), str(fig2_path), str(fig3_path), str(fig4_path)],
        },
    }
    (OUTPUT_DIR / "stage08_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== TAHAP 8 SELESAI ===")
    print(f"PCA 129 fitur: PC1={evr[0]*100:.2f}%, PC2={evr[1]*100:.2f}%, 80%={n_pc_80} PC, 90%={n_pc_90} PC, 95%={n_pc_95} PC")
    print(f"K-Means K={K_PERSONA} Sil={sil_k4:.4f} | Ward Sil={sil_ward_k4:.4f} | ARI={ari_km_ward:.4f}")
    print("\nProfil 4 Persona Klaster K-Means:")
    print(persona_df[["Klaster", "Jumlah_n", "Proporsi_Pct", "Dropout_Rate_Pct", "Graduate_Pct", "Enrolled_Pct", "Mean_Age", "Pct_SPP_Lancar", "Mean_PassRate_S2"]].to_string(index=False))


if __name__ == "__main__":
    main()
