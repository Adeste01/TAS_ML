"""
Tahap 6 — Verifikasi Landasan Matematis dan Perbandingan Implementasi NumPy Mandiri vs Scikit-Learn
Proyek TAS BD003 – Machine Learning / RPS MR-446 (S2 Sains Data, FSM UKSW)

Skrip ini memverifikasi implementasi mandiri LogisticRegressionNumPy pada dataset terproses
Tahap 5 (X_train_proc n=3.096 dan X_val_proc n=664; X_test_proc tetap TERKUNCI) melalui:
1. Gradient Checking numerik (beda hingga pusat vs gradien analitik).
2. Perbandingan presisi langsung (C=1.0) antara NumPy (Gradient Descent) dan scikit-learn (L-BFGS):
   - Bobot w (max abs diff, MAE, L2 diff, korelasi Pearson, cosine similarity) & bias b.
   - Nilai fungsi objektif L2-regularized & log-loss murni.
   - Probabilitas prediksi & seluruh metrik klasifikasi pada Train dan Validation.
   - Waktu komputasi & jumlah iterasi konvergensi.
3. Eksperimen sensitivitas laju belajar (eta = 0.05, 0.2, 0.5) dan kekuatan regularisasi L2
   (C in {0.01, 0.1, 1.0, 10.0}) antara NumPy vs scikit-learn.
4. Pembuatan 2 visualisasi ilmiah berbahasa Indonesia & ringkasan JSON/CSV.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from numpy_logistic_regression import LogisticRegressionNumPy
from preprocessing import PROJECT_ROOT, RANDOM_STATE


PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1_Score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
        "PR_AUC": round(float(average_precision_score(y_true, y_prob)), 4),
        "Log_Loss": round(float(log_loss(y_true, y_prob)), 6),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Muat matriks terproses Tahap 5 (hanya Train dan Validation; Test tetap terkunci!)
    train_df = pd.read_csv(PROCESSED_DIR / "train_processed.csv")
    val_df = pd.read_csv(PROCESSED_DIR / "val_processed.csv")

    feature_cols = [c for c in train_df.columns if c not in ("target_dropout", "Target_3class")]
    X_train = train_df[feature_cols].values.astype(np.float64)
    y_train = train_df["target_dropout"].values.astype(np.float64)
    X_val = val_df[feature_cols].values.astype(np.float64)
    y_val = val_df["target_dropout"].values.astype(np.float64)

    # 1. Verifikasi Gradien Analitik vs Beda Hingga Pusat (Finite Difference Gradient Check)
    checker = LogisticRegressionNumPy(C=1.0)
    grad_check = checker.check_gradients_finite_diff(X_train[:250], y_train[:250], eps=1e-6, seed=RANDOM_STATE)

    # 2. Perbandingan Utama pada Kondisi Setara (C = 1.0, fit_intercept = True, L2 penalty)
    t0 = time.perf_counter()
    np_model = LogisticRegressionNumPy(
        C=1.0, learning_rate=0.5, momentum=0.8, max_iter=8000, tol=1e-9, fit_intercept=True
    )
    np_model.fit(X_train, y_train)
    t_numpy_mom = time.perf_counter() - t0

    # Juga ukur Gradient Descent murni (tanpa momentum) untuk perbandingan laju konvergensi
    t0 = time.perf_counter()
    np_gd_plain = LogisticRegressionNumPy(
        C=1.0, learning_rate=0.5, momentum=0.0, max_iter=8000, tol=1e-9, fit_intercept=True
    )
    np_gd_plain.fit(X_train, y_train)
    t_numpy_plain = time.perf_counter() - t0

    t0 = time.perf_counter()
    sk_model = LogisticRegression(
        C=1.0, solver="lbfgs", tol=1e-10, max_iter=5000, fit_intercept=True, random_state=RANDOM_STATE
    )
    sk_model.fit(X_train, y_train.astype(int))
    t_sklearn = time.perf_counter() - t0

    w_np = np_model.weights_
    b_np = np_model.bias_
    w_sk = sk_model.coef_[0]
    b_sk = float(sk_model.intercept_[0])

    # Evaluasi kesesuaian numerik parameter dan fungsi objektif
    obj_np_train, ll_np_train = np_model.compute_objective(X_train, y_train, w_np, b_np)
    obj_sk_train, ll_sk_train = np_model.compute_objective(X_train, y_train, w_sk, b_sk)

    p_train_np = np_model.predict_proba(X_train)[:, 1]
    p_val_np = np_model.predict_proba(X_val)[:, 1]
    p_train_sk = sk_model.predict_proba(X_train)[:, 1]
    p_val_sk = sk_model.predict_proba(X_val)[:, 1]

    cos_sim = float(np.dot(w_np, w_sk) / (np.linalg.norm(w_np) * np.linalg.norm(w_sk)))
    pearson_w = float(np.corrcoef(w_np, w_sk)[0, 1])

    param_alignment = {
        "n_features": int(len(w_np)),
        "max_abs_weight_diff": float(np.max(np.abs(w_np - w_sk))),
        "mae_weight_diff": float(np.mean(np.abs(w_np - w_sk))),
        "l2_weight_diff": float(np.linalg.norm(w_np - w_sk)),
        "abs_bias_diff": float(abs(b_np - b_sk)),
        "weight_cosine_similarity": round(cos_sim, 10),
        "weight_pearson_r": round(pearson_w, 10),
        "objective_numpy_train": round(obj_np_train, 10),
        "objective_sklearn_train": round(obj_sk_train, 10),
        "abs_objective_diff": float(abs(obj_np_train - obj_sk_train)),
        "max_abs_val_prob_diff": float(np.max(np.abs(p_val_np - p_val_sk))),
        "pred_agreement_val_pct": round(float(np.mean((p_val_np >= 0.5) == (p_val_sk >= 0.5)) * 100), 4),
    }

    main_comparison_rows = [
        {
            "Implementasi": "NumPy Mandiri (GD + Momentum 0,8; lr=0,5)",
            "C": 1.0,
            "Iterasi": int(np_model.n_iter_),
            "Konvergen": bool(np_model.converged_),
            "Waktu_Detik": round(t_numpy_mom, 4),
            "Objektif_Train": round(obj_np_train, 6),
            "Norm_w_L2": round(float(np.linalg.norm(w_np)), 4),
            **{f"Train_{k}": v for k, v in compute_metrics(y_train, p_train_np).items()},
            **{f"Val_{k}": v for k, v in compute_metrics(y_val, p_val_np).items()},
        },
        {
            "Implementasi": "NumPy Mandiri (Batch GD Murni; lr=0,5)",
            "C": 1.0,
            "Iterasi": int(np_gd_plain.n_iter_),
            "Konvergen": bool(np_gd_plain.converged_),
            "Waktu_Detik": round(t_numpy_plain, 4),
            "Objektif_Train": round(np_gd_plain.compute_objective(X_train, y_train, np_gd_plain.weights_, np_gd_plain.bias_)[0], 6),
            "Norm_w_L2": round(float(np.linalg.norm(np_gd_plain.weights_)), 4),
            **{f"Train_{k}": v for k, v in compute_metrics(y_train, np_gd_plain.predict_proba(X_train)[:, 1]).items()},
            **{f"Val_{k}": v for k, v in compute_metrics(y_val, np_gd_plain.predict_proba(X_val)[:, 1]).items()},
        },
        {
            "Implementasi": "Scikit-Learn (L-BFGS Quasi-Newton)",
            "C": 1.0,
            "Iterasi": int(sk_model.n_iter_[0]),
            "Konvergen": True,
            "Waktu_Detik": round(t_sklearn, 4),
            "Objektif_Train": round(obj_sk_train, 6),
            "Norm_w_L2": round(float(np.linalg.norm(w_sk)), 4),
            **{f"Train_{k}": v for k, v in compute_metrics(y_train, p_train_sk).items()},
            **{f"Val_{k}": v for k, v in compute_metrics(y_val, p_val_sk).items()},
        },
    ]
    comp_df = pd.DataFrame(main_comparison_rows)
    comp_df.to_csv(OUTPUT_DIR / "stage06_numpy_vs_sklearn.csv", index=False, encoding="utf-8-sig")

    # 3. Analisis Konvergensi Laju Belajar (eta = 0.05, 0.2, 0.5) pada Batch GD Murni & Momentum
    lr_histories = {}
    for label_lr, lr_val, mom_val in [
        ("Batch GD (η = 0,05)", 0.05, 0.0),
        ("Batch GD (η = 0,20)", 0.20, 0.0),
        ("Batch GD (η = 0,50)", 0.50, 0.0),
        ("GD + Momentum 0,8 (η = 0,50)", 0.50, 0.8),
    ]:
        m_lr = LogisticRegressionNumPy(C=1.0, learning_rate=lr_val, momentum=mom_val, max_iter=1500, tol=1e-9)
        m_lr.fit(X_train, y_train)
        lr_histories[label_lr] = m_lr.loss_history_

    # 4. Uji Sensitivitas Regularisasi L2 (C in {0.01, 0.1, 1.0, 10.0}): NumPy vs Scikit-Learn
    reg_rows = []
    for c_val in [0.01, 0.1, 1.0, 10.0]:
        m_np_c = LogisticRegressionNumPy(
            C=c_val, learning_rate=0.4, momentum=0.8, max_iter=15000, tol=1e-9
        ).fit(X_train, y_train)
        m_sk_c = LogisticRegression(
            C=c_val, solver="lbfgs", tol=1e-10, max_iter=5000, random_state=RANDOM_STATE
        ).fit(X_train, y_train.astype(int))

        p_val_np_c = m_np_c.predict_proba(X_val)[:, 1]
        p_val_sk_c = m_sk_c.predict_proba(X_val)[:, 1]

        reg_rows.append(
            {
                "C": c_val,
                "Lambda": round(1.0 / c_val, 4),
                "Norm_w_NumPy": round(float(np.linalg.norm(m_np_c.weights_)), 4),
                "Norm_w_Sklearn": round(float(np.linalg.norm(m_sk_c.coef_[0])), 4),
                "Max_Abs_Diff_w": float(np.max(np.abs(m_np_c.weights_ - m_sk_c.coef_[0]))),
                "Val_ROC_AUC_NumPy": round(float(roc_auc_score(y_val, p_val_np_c)), 5),
                "Val_ROC_AUC_Sklearn": round(float(roc_auc_score(y_val, p_val_sk_c)), 5),
                "Val_LogLoss_NumPy": round(float(log_loss(y_val, p_val_np_c)), 5),
                "Val_LogLoss_Sklearn": round(float(log_loss(y_val, p_val_sk_c)), 5),
                "Val_F1_NumPy": round(float(f1_score(y_val, (p_val_np_c >= 0.5).astype(int))), 4),
                "Val_F1_Sklearn": round(float(f1_score(y_val, (p_val_sk_c >= 0.5).astype(int))), 4),
            }
        )
    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(OUTPUT_DIR / "stage06_l2_regularization_study.csv", index=False, encoding="utf-8-sig")

    # ==================== VISUALISASI ILMIAH (2 GAMBAR) ====================
    sns.set_theme(style="whitegrid", font_scale=0.94)

    # GAMBAR 1: Kurva Konvergensi Objektif & Kesesuaian Bobot NumPy vs Scikit-Learn
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=180)

    palette_lr = ["#90A4AE", "#1E88E5", "#2E7D32", "#C62828"]
    for (lbl, hist), clr in zip(lr_histories.items(), palette_lr):
        axes[0].plot(np.arange(1, len(hist) + 1), hist, label=lbl, color=clr, linewidth=2.0)
    axes[0].axhline(obj_sk_train, color="#222222", linestyle="--", linewidth=1.4, label=f"Optimum Scikit-Learn ({obj_sk_train:.5f})")
    axes[0].set_xlim(0, 1500)
    axes[0].set_ylim(obj_sk_train - 0.015, 0.72)
    axes[0].set_xlabel("Iterasi Gradient Descent")
    axes[0].set_ylabel("Nilai Fungsi Objektif J(w, b) [Log-Loss + L2]")
    axes[0].set_title("Konvergensi Optimisasi NumPy Mandiri (C = 1,0)", fontweight="bold", pad=8)
    axes[0].legend(fontsize=8.2, frameon=True, loc="upper right")

    axes[1].scatter(w_sk, w_np, color="#1565C0", alpha=0.80, s=36, edgecolor="white", linewidth=0.5, label="129 Bobot Fitur (w_j)")
    lim_min = min(w_sk.min(), w_np.min()) - 0.15
    lim_max = max(w_sk.max(), w_np.max()) + 0.15
    axes[1].plot([lim_min, lim_max], [lim_min, lim_max], color="#C62828", linestyle="--", linewidth=1.5, label="Garis Identitas (y = x)")
    axes[1].set_xlim(lim_min, lim_max)
    axes[1].set_ylim(lim_min, lim_max)
    axes[1].set_xlabel("Koefisien Bobot Scikit-Learn (L-BFGS)")
    axes[1].set_ylabel("Koefisien Bobot NumPy Mandiri (GD + Momentum)")
    axes[1].set_title("Verifikasi Kesesuaian 129 Bobot Model (NumPy vs Scikit-Learn)", fontweight="bold", pad=8)
    axes[1].legend(fontsize=8.5, loc="upper left", frameon=True)
    axes[1].text(
        0.96,
        0.06,
        (
            f"Korelasi Pearson r = {param_alignment['weight_pearson_r']:.8f}\n"
            f"Max |Δw| = {param_alignment['max_abs_weight_diff']:.2e}\n"
            f"|Δb| = {param_alignment['abs_bias_diff']:.2e}\n"
            f"Max |Δp_val| = {param_alignment['max_abs_val_prob_diff']:.2e}\n"
            f"Kesepakatan Prediksi Val = {param_alignment['pred_agreement_val_pct']:.2f}%"
        ),
        transform=axes[1].transAxes,
        ha="right",
        va="bottom",
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.92, edgecolor="#CCCCCC"),
    )

    fig.suptitle(
        "Verifikasi Matematis & Numerik Implementasi Logistic Regression L2 Mandiri (NumPy vs Scikit-Learn)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig1_path = FIG_DIR / "fig06_1_konvergensi_dan_verifikasi_numpy.png"
    fig.savefig(fig1_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # GAMBAR 2: Pengaruh Regularisasi L2 (C = 1/lambda) terhadap Norm ||w||_2 dan Performa Validasi
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)
    x_pos = np.arange(len(reg_df))
    c_labels = [f"C = {c}\n(λ = {lam:g})" for c, lam in zip(reg_df["C"], reg_df["Lambda"])]

    axes[0].plot(x_pos, reg_df["Norm_w_NumPy"], marker="o", markersize=8, linewidth=2.2, color="#C62828", label="NumPy Mandiri")
    axes[0].plot(x_pos, reg_df["Norm_w_Sklearn"], marker="x", markersize=9, linestyle="--", linewidth=1.8, color="#1565C0", label="Scikit-Learn")
    for xi, yi in zip(x_pos, reg_df["Norm_w_NumPy"]):
        axes[0].text(xi, yi + 0.35, f"{yi:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#333333")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(c_labels, fontsize=8.8)
    axes[0].set_ylabel(r"Norm L2 Vektor Bobot $\|\mathbf{w}\|_2$")
    axes[0].set_ylim(0, reg_df["Norm_w_NumPy"].max() * 1.18)
    axes[0].set_title("Efek Penyusutan Bobot Regularisasi L2 (Shrinkage)", fontweight="bold", pad=8)
    axes[0].legend(fontsize=8.8, frameon=True)

    ax_ll = axes[1].twinx()
    l1 = axes[1].plot(x_pos, reg_df["Val_ROC_AUC_NumPy"], marker="o", markersize=7.5, linewidth=2.2, color="#1565C0", label="ROC-AUC Validasi (NumPy)")
    l2 = axes[1].plot(x_pos, reg_df["Val_ROC_AUC_Sklearn"], marker="x", markersize=8.5, linestyle="--", linewidth=1.6, color="#0D47A1", label="ROC-AUC Validasi (Sklearn)")
    l3 = ax_ll.plot(x_pos, reg_df["Val_LogLoss_NumPy"], marker="s", markersize=7.0, linewidth=2.0, color="#E65100", label="Log-Loss Validasi (NumPy)")
    l4 = ax_ll.plot(x_pos, reg_df["Val_LogLoss_Sklearn"], marker="+", markersize=9.0, linestyle=":", linewidth=1.6, color="#BF360C", label="Log-Loss Validasi (Sklearn)")
    for xi, auc_v, ll_v in zip(x_pos, reg_df["Val_ROC_AUC_NumPy"], reg_df["Val_LogLoss_NumPy"]):
        axes[1].text(xi, auc_v + 0.0022, f"{auc_v:.4f}", ha="center", va="bottom", fontsize=8.0, color="#0D47A1", fontweight="bold")
        ax_ll.text(xi, ll_v - 0.0045, f"{ll_v:.4f}", ha="center", va="top", fontsize=8.0, color="#BF360C", fontweight="bold")

    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(c_labels, fontsize=8.8)
    axes[1].set_ylabel("ROC-AUC Validation Set", color="#0D47A1")
    axes[1].set_ylim(0.875, 0.910)
    ax_ll.set_ylabel("Binary Log-Loss Validation Set", color="#BF360C")
    ax_ll.set_ylim(0.320, 0.415)
    ax_ll.grid(False)
    axes[1].set_title("Ekuivalensi Performa Lintas Kekuatan Regularisasi L2", fontweight="bold", pad=8)
    lines = l1 + l2 + l3 + l4
    axes[1].legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=7.6, frameon=True)

    fig.suptitle(
        "Analisis Matematis Regularisasi L2: Penyusutan Bobot dan Performa Generalisasi (NumPy vs Scikit-Learn)",
        fontsize=11.8,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig2_path = FIG_DIR / "fig06_2_analisis_regularisasi_l2_numpy.png"
    fig.savefig(fig2_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "gradient_check_finite_difference": grad_check,
        "parameter_alignment_C1": param_alignment,
        "main_comparison_C1": main_comparison_rows,
        "l2_regularization_study": reg_rows,
        "artifacts": {
            "numpy_module": str(PROJECT_ROOT / "src" / "numpy_logistic_regression.py"),
            "comparison_csv": str(OUTPUT_DIR / "stage06_numpy_vs_sklearn.csv"),
            "regularization_csv": str(OUTPUT_DIR / "stage06_l2_regularization_study.csv"),
            "figures": [str(fig1_path), str(fig2_path)],
        },
    }
    summary_path = OUTPUT_DIR / "stage06_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== RINGKASAN EKSEKUSI TAHAP 6: MATEMATIKA & IMPLEMENTASI NUMPY MANDIRI ===")
    print("1. Gradient Checking (Finite Difference):", json.dumps(grad_check, indent=2))
    print("2. Kesesuaian Parameter (C = 1.0):", json.dumps(param_alignment, indent=2))
    print("\n3. Tabel Perbandingan Utama (C = 1.0):")
    print(comp_df[["Implementasi", "Iterasi", "Waktu_Detik", "Objektif_Train", "Val_Accuracy", "Val_Recall", "Val_F1_Score", "Val_ROC_AUC", "Val_PR_AUC"]].to_string(index=False))
    print("\n4. Sensitivitas Regularisasi L2 (NumPy vs Scikit-Learn):")
    print(reg_df.to_string(index=False))


if __name__ == "__main__":
    main()
