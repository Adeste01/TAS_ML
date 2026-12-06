"""
Tahap 7 — Eksperimen dan Perbandingan Supervised Learning (9 Model)
Proyek TAS BD003 – Machine Learning / RPS MR-446 (S2 Sains Data, FSM UKSW)

Skrip ini mengeksekusi eksperimen komparatif yang adil dan bebas data leakage terhadap
9 model klasifikasi (1 Baseline + 8 Algoritma Supervised Learning sesuai Soal 4 TAS):
  0. Baseline (Dummy Majority Classifier)
  1. Logistic Regression (L2, C=1.0)
  2. Decision Tree
  3. Random Forest
  4. Support Vector Machine (SVM - RBF)
  5. k-Nearest Neighbors (k-NN)
  6. Gaussian Naive Bayes
  7. Gradient Boosting
  8. XGBoost

Prosedur Adil & Bebas Leakage:
- Seluruh 9 model dibungkus dalam scikit-learn Pipeline (DomainFeatureEngineer -> ColumnTransformer -> Model).
- Partisi konsisten dari data/processed/split_indices.json (Train 3.096 / Val 664 / Test 664).
- Stratified 5-Fold CV dieksekusi pada Train (pipeline di-fit ulang pada setiap fold).
- Evaluasi seragam: Accuracy, Precision, Recall, F1-Score, ROC-AUC, PR-AUC, serta waktu latih & prediksi.
- Test Set HANYA digunakan untuk pelaporan skor pengujian komparatif (tidak dipakai memilih/tuning parameter).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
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


def get_prob_positive(estimator, X: pd.DataFrame) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)[:, 1]
    if hasattr(estimator, "decision_function"):
        scores = estimator.decision_function(X)
        return 1.0 / (1.0 + np.exp(-scores))
    return estimator.predict(X).astype(float)


def eval_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
        "PR_AUC": round(float(average_precision_score(y_true, y_prob)), 4),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Muat data mentah & indeks partisi permanen Tahap 5 (konsisten 100%)
    X_all, y_bin_all, _ = load_raw_dataset()
    split_data = json.loads((PROCESSED_DIR / "split_indices.json").read_text(encoding="utf-8"))
    train_idx = np.array(split_data["train"])
    val_idx = np.array(split_data["val"])
    test_idx = np.array(split_data["test"])

    X_train = X_all.iloc[train_idx].reset_index(drop=True)
    y_train = y_bin_all.iloc[train_idx].values
    X_val = X_all.iloc[val_idx].reset_index(drop=True)
    y_val = y_bin_all.iloc[val_idx].values
    X_test = X_all.iloc[test_idx].reset_index(drop=True)
    y_test = y_bin_all.iloc[test_idx].values

    input_cols = list(X_train.columns)

    # 2. Definisi 9 Model Supervised (Baseline + 8 Algoritma Klasifikasi Soal 4)
    models_spec = [
        (
            "Baseline (Dummy Majority)",
            "strategy='most_frequent'",
            DummyClassifier(strategy="most_frequent"),
        ),
        (
            "Logistic Regression",
            "C=1.0, L2, solver='lbfgs', max_iter=2000",
            LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=RANDOM_STATE),
        ),
        (
            "Decision Tree",
            "criterion='gini', max_depth=None (default)",
            DecisionTreeClassifier(criterion="gini", random_state=RANDOM_STATE),
        ),
        (
            "Random Forest",
            "n_estimators=200, max_features='sqrt'",
            RandomForestClassifier(
                n_estimators=200, max_features="sqrt", random_state=RANDOM_STATE, n_jobs=-1
            ),
        ),
        (
            "Support Vector Machine (RBF)",
            "kernel='rbf', C=1.0, gamma='scale'",
            SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=RANDOM_STATE),
        ),
        (
            "k-Nearest Neighbors",
            "n_neighbors=11, weights='distance', p=2",
            KNeighborsClassifier(n_neighbors=11, weights="distance", metric="euclidean", n_jobs=-1),
        ),
        (
            "Gaussian Naive Bayes",
            "var_smoothing=1e-9 (default)",
            GaussianNB(),
        ),
        (
            "Gradient Boosting",
            "n_estimators=150, lr=0.05, max_depth=3",
            GradientBoostingClassifier(
                n_estimators=150, learning_rate=0.05, max_depth=3, random_state=RANDOM_STATE
            ),
        ),
        (
            "XGBoost",
            "n_estimators=200, lr=0.05, max_depth=4, sub=0.8",
            XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=4,
            ),
        ),
    ]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }

    rows = []
    val_curves = {}
    test_curves = {}
    cms_val = {}

    for name, param_str, clf in models_spec:
        pipe = Pipeline(
            [
                (
                    "preprocessor",
                    build_preprocessor(
                        input_columns=input_cols,
                        use_feature_engineering=True,
                        encode_nominal=True,
                        min_frequency=20,
                        scale_numeric=True,
                    ),
                ),
                ("classifier", clf),
            ]
        )

        # Stratified 5-Fold CV di dalam X_train (pipeline di-fit ulang per fold -> 0 leakage!)
        cv_res = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring=scoring, return_train_score=False, n_jobs=1
        )

        # Fit pada X_train penuh dan ukur waktu pelatihan & prediksi
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_sec = time.perf_counter() - t0

        p_train = get_prob_positive(pipe, X_train)
        t_p0 = time.perf_counter()
        p_val = get_prob_positive(pipe, X_val)
        pred_val_ms = (time.perf_counter() - t_p0) * 1000.0
        p_test = get_prob_positive(pipe, X_test)

        m_tr = eval_metrics(y_train, p_train)
        m_va = eval_metrics(y_val, p_val)
        m_te = eval_metrics(y_test, p_test)

        # Simpan kurva ROC & PR pada Validation (untuk pemilihan model & visualisasi)
        fpr_v, tpr_v, _ = roc_curve(y_val, p_val)
        prec_v, rec_v, _ = precision_recall_curve(y_val, p_val)
        val_curves[name] = {
            "fpr": fpr_v,
            "tpr": tpr_v,
            "roc_auc": m_va["ROC_AUC"],
            "prec": prec_v,
            "rec": rec_v,
            "pr_auc": m_va["PR_AUC"],
        }
        fpr_t, tpr_t, _ = roc_curve(y_test, p_test)
        test_curves[name] = {"fpr": fpr_t, "tpr": tpr_t, "roc_auc": m_te["ROC_AUC"]}
        cms_val[name] = confusion_matrix(y_val, (p_val >= 0.5).astype(int)).tolist()

        rows.append(
            {
                "Model": name,
                "Parameter_Utama": param_str,
                "CV5_F1_Mean": round(float(np.mean(cv_res["test_f1"])), 4),
                "CV5_F1_Std": round(float(np.std(cv_res["test_f1"])), 4),
                "CV5_ROCAUC_Mean": round(float(np.mean(cv_res["test_roc_auc"])), 4),
                "CV5_ROCAUC_Std": round(float(np.std(cv_res["test_roc_auc"])), 4),
                "CV5_PRAUC_Mean": round(float(np.mean(cv_res["test_pr_auc"])), 4),
                "CV5_Recall_Mean": round(float(np.mean(cv_res["test_recall"])), 4),
                "Train_Acc": m_tr["Accuracy"],
                "Train_F1": m_tr["F1"],
                "Train_ROCAUC": m_tr["ROC_AUC"],
                "Val_Acc": m_va["Accuracy"],
                "Val_Precision": m_va["Precision"],
                "Val_Recall": m_va["Recall"],
                "Val_F1": m_va["F1"],
                "Val_ROCAUC": m_va["ROC_AUC"],
                "Val_PRAUC": m_va["PR_AUC"],
                "Test_Acc": m_te["Accuracy"],
                "Test_Precision": m_te["Precision"],
                "Test_Recall": m_te["Recall"],
                "Test_F1": m_te["F1"],
                "Test_ROCAUC": m_te["ROC_AUC"],
                "Test_PRAUC": m_te["PR_AUC"],
                "Gap_Train_Val_F1": round(m_tr["F1"] - m_va["F1"], 4),
                "Waktu_Latih_Detik": round(fit_sec, 4),
                "Waktu_Prediksi_Val_ms": round(pred_val_ms, 2),
            }
        )
        print(
            f"[OK] {name:<30} | CV5 F1={rows[-1]['CV5_F1_Mean']:.4f}±{rows[-1]['CV5_F1_Std']:.4f} "
            f"| Val F1={m_va['F1']:.4f} AUC={m_va['ROC_AUC']:.4f} PR={m_va['PR_AUC']:.4f} "
            f"| Test F1={m_te['F1']:.4f} AUC={m_te['ROC_AUC']:.4f} | t={fit_sec:.3f}s",
            flush=True,
        )

    res_df = pd.DataFrame(rows)
    res_sorted = res_df.sort_values(by=["CV5_ROCAUC_Mean", "Val_ROCAUC"], ascending=False).reset_index(drop=True)
    csv_path = OUTPUT_DIR / "stage07_supervised_results.csv"
    res_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # ==================== VISUALISASI ILMIAH (3 GAMBAR) ====================
    sns.set_theme(style="whitegrid", font_scale=0.92)

    # GAMBAR 1: Perbandingan Skor Multi-Metrik (CV5 F1, Val F1, Test F1, Val ROC-AUC, Val PR-AUC) & Gap Overfitting
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.0), dpi=180, gridspec_kw={"width_ratios": [1.3, 1.0]})

    plot_df = res_sorted.copy()
    y_pos = np.arange(len(plot_df))
    h = 0.26
    axes[0].barh(y_pos - h, plot_df["Train_F1"], height=h, label="Training F1", color="#90CAF9", edgecolor="#1565C0", linewidth=0.5)
    axes[0].barh(y_pos, plot_df["Val_F1"], height=h, label="Validation F1", color="#1565C0", edgecolor="#0D47A1", linewidth=0.5)
    axes[0].barh(y_pos + h, plot_df["Test_F1"], height=h, label="Testing F1", color="#2E7D32", edgecolor="#1B5E20", linewidth=0.5)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(plot_df["Model"], fontsize=8.8)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.12)
    axes[0].set_xlabel("Skor F1 (Kelas Positif: Dropout)")
    axes[0].set_title("Perbandingan F1-Score: Train vs Validation vs Testing", fontweight="bold", pad=8)
    axes[0].legend(loc="lower right", fontsize=8.4, frameon=True)
    for i_r, row in plot_df.iterrows():
        axes[0].text(row["Val_F1"] + 0.012, i_r, f"{row['Val_F1']:.3f}", va="center", fontsize=7.6, color="#0D47A1", fontweight="bold")
        axes[0].text(row["Test_F1"] + 0.012, i_r + h, f"{row['Test_F1']:.3f}", va="center", fontsize=7.6, color="#1B5E20", fontweight="bold")

    # Panel kanan: CV 5-Fold ROC-AUC (Mean ± Std) & PR-AUC
    axes[1].errorbar(
        plot_df["CV5_ROCAUC_Mean"],
        y_pos - 0.14,
        xerr=plot_df["CV5_ROCAUC_Std"],
        fmt="o",
        color="#1565C0",
        ecolor="#64B5F6",
        elinewidth=2.0,
        capsize=4,
        markersize=7,
        label="5-Fold CV ROC-AUC (Mean ± SD)",
    )
    axes[1].scatter(
        plot_df["CV5_PRAUC_Mean"],
        y_pos + 0.14,
        marker="s",
        color="#E65100",
        s=52,
        label="5-Fold CV PR-AUC (Mean)",
    )
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([""] * len(plot_df))
    axes[1].invert_yaxis()
    axes[1].set_xlim(0.28, 1.00)
    axes[1].set_xlabel("Skor Diskriminasi (Area Under Curve)")
    axes[1].set_title("5-Fold Stratified CV: ROC-AUC & PR-AUC (Data Latih)", fontweight="bold", pad=8)
    axes[1].legend(loc="center left", fontsize=8.2, frameon=True)
    for i_r, row in plot_df.iterrows():
        axes[1].text(row["CV5_ROCAUC_Mean"] + 0.015, i_r - 0.14, f"{row['CV5_ROCAUC_Mean']:.3f}", va="center", fontsize=7.8, color="#0D47A1", fontweight="bold")
        axes[1].text(row["CV5_PRAUC_Mean"] + 0.015, i_r + 0.14, f"{row['CV5_PRAUC_Mean']:.3f}", va="center", fontsize=7.8, color="#BF360C", fontweight="bold")

    fig.suptitle(
        "Komparasi Performa 9 Algoritma Supervised Learning (Pipeline Bebas Data Leakage)",
        fontsize=12.2,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig1_path = FIG_DIR / "fig07_1_komparasi_9_model_supervised.png"
    fig.savefig(fig1_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # GAMBAR 2: Kurva ROC & Precision-Recall Komparatif (Validation Set, n = 664)
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.8), dpi=180)
    top_order = list(res_sorted["Model"])
    colors_9 = [
        "#C62828", "#1565C0", "#2E7D32", "#E65100", "#6A1B9A",
        "#00838F", "#8D6E63", "#546E7A", "#BDBDBD"
    ]
    for m_name, clr in zip(top_order, colors_9):
        c = val_curves[m_name]
        ls = "--" if "Baseline" in m_name else "-"
        lw = 2.2 if m_name in top_order[:4] else 1.4
        axes[0].plot(c["fpr"], c["tpr"], linestyle=ls, linewidth=lw, color=clr, label=f"{m_name} ({c['roc_auc']:.3f})")
        axes[1].plot(c["rec"], c["prec"], linestyle=ls, linewidth=lw, color=clr, label=f"{m_name} ({c['pr_auc']:.3f})")

    axes[0].plot([0, 1], [0, 1], color="#444444", linestyle=":", linewidth=1.0)
    axes[0].set_xlabel("False Positive Rate (1 - Spesifisitas)")
    axes[0].set_ylabel("True Positive Rate (Recall / Sensitivitas)")
    axes[0].set_title("Kurva ROC Komparatif (Validation Set, n = 664)", fontweight="bold", pad=8)
    axes[0].legend(loc="lower right", fontsize=7.6, frameon=True)

    prevalence = float(y_val.mean())
    axes[1].axhline(prevalence, color="#444444", linestyle=":", linewidth=1.0, label=f"Prevalensi Dropout ({prevalence:.3f})")
    axes[1].set_xlabel("Recall (Sensitivitas)")
    axes[1].set_ylabel("Precision (Presisi)")
    axes[1].set_ylim(0.25, 1.03)
    axes[1].set_title("Kurva Precision-Recall Komparatif (Validation Set)", fontweight="bold", pad=8)
    axes[1].legend(loc="lower left", fontsize=7.5, frameon=True)

    fig.suptitle(
        "Evaluasi Kurva ROC dan Precision-Recall Lintas 9 Algoritma Supervised Learning",
        fontsize=12.2,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig2_path = FIG_DIR / "fig07_2_roc_pr_curves_9_model.png"
    fig.savefig(fig2_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # GAMBAR 3: Efisiensi Komputasi (Waktu Latih) vs Performa ROC-AUC Validasi
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=180)
    non_base = res_sorted[res_sorted["Model"] != "Baseline (Dummy Majority)"].copy()
    sc = ax.scatter(
        non_base["Waktu_Latih_Detik"],
        non_base["Val_ROCAUC"],
        s=non_base["Val_F1"] * 320,
        c=non_base["Val_PRAUC"],
        cmap="viridis",
        edgecolor="#222222",
        linewidth=0.9,
        alpha=0.90,
    )
    cbar = fig.colorbar(sc, ax=ax, shrink=0.88)
    cbar.set_label("Validation PR-AUC")

    offsets = {
        "XGBoost": (0.85, 0.916),
        "Gradient Boosting": (1.82, 0.914),
        "Random Forest": (1.28, 0.870),
        "Logistic Regression": (0.12, 0.915),
        "Support Vector Machine (RBF)": (2.05, 0.852),
        "k-Nearest Neighbors": (0.32, 0.866),
        "Decision Tree": (0.40, 0.735),
        "Gaussian Naive Bayes": (0.32, 0.832),
    }
    for _, r in non_base.iterrows():
        tx, ty = offsets.get(r["Model"], (r["Waktu_Latih_Detik"] + 0.05, r["Val_ROCAUC"] + 0.005))
        ax.annotate(
            f"{r['Model']}\n(F1={r['Val_F1']:.3f}, t={r['Waktu_Latih_Detik']:.2f}s)",
            xy=(r["Waktu_Latih_Detik"], r["Val_ROCAUC"]),
            xytext=(tx, ty),
            fontsize=8.0,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.82, edgecolor="#DDDDDD"),
            arrowprops=dict(arrowstyle="->", color="#666666", lw=0.8, shrinkA=2, shrinkB=5),
        )
    ax.set_xlabel("Waktu Pelatihan pada CPU Laptop Standar (Detik)")
    ax.set_ylabel("Validation ROC-AUC")
    ax.set_title(
        "Trade-off Efisiensi Komputasi vs Performa Diskriminasi (Ukuran Titik = Val F1)",
        fontweight="bold",
        pad=10,
    )
    ax.set_xlim(-0.12, non_base["Waktu_Latih_Detik"].max() * 1.16)
    ax.set_ylim(non_base["Val_ROCAUC"].min() - 0.025, 0.935)
    plt.tight_layout()
    fig3_path = FIG_DIR / "fig07_3_tradeoff_komputasi_performa.png"
    fig.savefig(fig3_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "n_models": len(rows),
        "split_sizes": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
        "cv_strategy": "Stratified 5-Fold CV di dalam X_train (pipeline di-fit ulang per fold)",
        "ranking_by_cv5_roc_auc": res_sorted[
            ["Model", "CV5_ROCAUC_Mean", "CV5_F1_Mean", "Val_ROCAUC", "Val_PRAUC", "Val_F1", "Test_ROCAUC", "Test_F1", "Waktu_Latih_Detik"]
        ].to_dict(orient="records"),
        "full_results": rows,
        "validation_confusion_matrices": cms_val,
        "artifacts": {
            "results_csv": str(csv_path),
            "figures": [str(fig1_path), str(fig2_path), str(fig3_path)],
        },
    }
    (OUTPUT_DIR / "stage07_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== TAHAP 7 SELESAI: 9 MODEL BERHASIL DIEVALUASI ===")


if __name__ == "__main__":
    main()
