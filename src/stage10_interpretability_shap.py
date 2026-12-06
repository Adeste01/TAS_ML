"""
Tahap 10 — Interpretabilitas Model (Explainable AI: Feature Importance, Permutation Importance, SHAP & Kalibrasi)
Proyek TAS BD003 – Machine Learning / RPS MR-446 (S2 Sains Data, FSM UKSW)

Skrip ini menganalisis keterjelasan model terbaik final (Gradient Boosting Tuned)
yang telah disimpan pada Tahap 9 (models/best_model_stage09.joblib):
1. Perbandingan 3 metode kepentingan fitur global:
   - Built-in Impurity Feature Importance (Gradient Boosting)
   - Model-Agnostic Permutation Importance pada Test Set (n_repeats=15, scoring='roc_auc')
   - Global Mean |SHAP| menggunakan shap.TreeExplainer (Lundberg & Lee, 2017)
2. SHAP Beeswarm Summary & SHAP Dependence Interaction (pass_rate_sem2 x Tuition fees up to date).
3. Interpretasi SHAP Lokal untuk 4 kasus kontras pada Test Set (TP, TN, FP Enrolled, FN Silent Dropout).
4. Evaluasi Kalibrasi Probabilitas (Reliability Diagram, Brier Score, ECE) dan
   Verifikasi Zona Kepercayaan Risiko 3-Tingkat (Rendah <0,24 | Menengah 0,24–0,49 | Tinggi >=0,50).
5. Menyimpan hasil CSV/JSON dan 4 visualisasi ilmiah berbahasa Indonesia.
"""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import brier_score_loss, roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from preprocessing import (
    ALL_ENGINEERED_COLS,
    PROJECT_ROOT,
    RANDOM_STATE,
    load_raw_dataset,
)


PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Menghitung Expected Calibration Error (ECE) berbasis bin seragam [0, 1]."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if np.any(mask):
            acc_bin = float(np.mean(y_true[mask]))
            conf_bin = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(acc_bin - conf_bin)
    return float(ece)


def clean_feature_label(name: str) -> str:
    short = name.split("__", 1)[-1]
    mapping = {
        "failed_units_sem2": "MK Gagal Sem. 2 (FE)",
        "pass_rate_sem2": "Rasio Lulus Sem. 2 (FE)",
        "Tuition fees up to date": "SPP Lancar (0/1)",
        "pass_rate_sem1": "Rasio Lulus Sem. 1 (FE)",
        "financial_risk_score": "Skor Risiko Finansial (FE)",
        "failed_units_sem1": "MK Gagal Sem. 1 (FE)",
        "Age at enrollment": "Usia saat Masuk",
        "grade_admission_diff": "Selisih Nilai Masuk (FE)",
        "Curricular units 2nd sem (grade)": "Nilai Sem. 2",
        "Curricular units 2nd sem (approved)": "MK Lulus Sem. 2",
        "Curricular units 2nd sem (evaluations)": "Evaluasi Sem. 2",
        "Curricular units 2nd sem (enrolled)": "MK Diambil Sem. 2",
        "Curricular units 1st sem (approved)": "MK Lulus Sem. 1",
        "Curricular units 1st sem (grade)": "Nilai Sem. 1",
        "Curricular units 1st sem (evaluations)": "Evaluasi Sem. 1",
        "Curricular units 1st sem (enrolled)": "MK Diambil Sem. 1",
        "Admission grade": "Nilai Seleksi Masuk",
        "Previous qualification (grade)": "Nilai Kualifikasi Sblm.",
        "delta_grade_s2_s1": "Tren Nilai S2-S1 (FE)",
        "delta_approved_s2_s1": "Tren Lulus S2-S1 (FE)",
        "eval_rate_sem1": "Rasio Evaluasi Sem. 1 (FE)",
        "is_mature_student": "Mahasiswa Dewasa >=23th (FE)",
        "Scholarship holder": "Penerima Beasiswa (0/1)",
        "Debtor": "Status Penunggak (0/1)",
        "Gender": "Gender Laki-laki (0/1)",
        "GDP": "GDP Makroekonomi",
    }
    return mapping.get(short, short)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Muat data, indeks partisi tetap, & model teroptimasi Tahap 9
    X_all, y_bin_all, y_3c_all = load_raw_dataset()
    split_data = json.loads((PROCESSED_DIR / "split_indices.json").read_text(encoding="utf-8"))
    val_idx = np.array(split_data["val"])
    test_idx = np.array(split_data["test"])

    X_val = X_all.iloc[val_idx].reset_index(drop=True)
    y_val = y_bin_all.iloc[val_idx].values

    X_test = X_all.iloc[test_idx].reset_index(drop=True)
    y_test = y_bin_all.iloc[test_idx].values
    y3_test = y_3c_all.iloc[test_idx].values

    best_model = joblib.load(MODELS_DIR / "best_model_stage09.joblib")
    lr_model = joblib.load(MODELS_DIR / "tuned_lr_stage09.joblib")
    metadata = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    th_opt = float(metadata["early_warning_threshold_val"])

    prep = best_model.named_steps["preprocessor"]
    clf = best_model.named_steps["classifier"]

    X_test_proc = prep.transform(X_test)
    fnames_raw = list(prep.named_steps["column_transform"].get_feature_names_out())
    fnames_base = [f.split("__", 1)[-1] for f in fnames_raw]
    is_eng = [b in ALL_ENGINEERED_COLS for b in fnames_base]

    # ==================== 1. BUILT-IN, PERMUTATION IMPORTANCE & GLOBAL SHAP ====================
    print("=== [1/4] Menghitung Built-in Importance, Permutation Importance, dan TreeSHAP ===", flush=True)
    builtin_imp = clf.feature_importances_

    # Permutation Importance pada ruang fitur terproses Test Set (n_repeats=15, scoring='roc_auc')
    perm_proc = permutation_importance(
        clf,
        X_test_proc,
        y_test,
        scoring="roc_auc",
        n_repeats=15,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    # Juga Permutation Importance pada 36 fitur mentah (tingkat pipeline penuh — sangat berguna untuk pengguna!)
    perm_raw = permutation_importance(
        best_model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=15,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    perm_raw_df = pd.DataFrame(
        {
            "Fitur_Mentah": list(X_test.columns),
            "Perm_ROCAUC_Drop_Mean": np.round(perm_raw.importances_mean, 5),
            "Perm_ROCAUC_Drop_Std": np.round(perm_raw.importances_std, 5),
        }
    ).sort_values("Perm_ROCAUC_Drop_Mean", ascending=False).reset_index(drop=True)
    perm_raw_df.to_csv(OUTPUT_DIR / "stage10_permutation_raw_features.csv", index=False, encoding="utf-8-sig")

    # TreeSHAP (exact log-odds attribution pada GradientBoostingClassifier)
    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_test_proc)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    elif shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]
    base_val = float(np.atleast_1d(explainer.expected_value)[-1])
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)

    # Verifikasi sifat aditif eksak SHAP: base_val + sum(shap_i) == raw log-odds decision_function!
    raw_margins = clf.decision_function(X_test_proc)
    shap_reconstructed = base_val + np.sum(shap_values, axis=1)
    max_shap_additivity_err = float(np.max(np.abs(raw_margins - shap_reconstructed)))
    print(f"Verifikasi aditivitas eksak TreeSHAP: max|margin - (E[f]+sum(phi))| = {max_shap_additivity_err:.2e}", flush=True)

    global_df = pd.DataFrame(
        {
            "Fitur_Terproses": fnames_raw,
            "Nama_Fitur": fnames_base,
            "Label_ID": [clean_feature_label(f) for f in fnames_raw],
            "Fitur_Rekayasa_Baru": is_eng,
            "Builtin_Importance": np.round(builtin_imp, 5),
            "Perm_ROCAUC_Drop_Mean": np.round(perm_proc.importances_mean, 5),
            "Perm_ROCAUC_Drop_Std": np.round(perm_proc.importances_std, 5),
            "SHAP_Mean_Abs": np.round(mean_abs_shap, 5),
        }
    ).sort_values("SHAP_Mean_Abs", ascending=False).reset_index(drop=True)
    global_df.to_csv(OUTPUT_DIR / "stage10_global_interpretability.csv", index=False, encoding="utf-8-sig")

    # ==================== 2. STUDI KASUS LOKAL SHAP (4 KASUS KONTRAS PADA TEST SET) ====================
    print("=== [2/4] Mengekstrak 4 Kasus Kontras Lokal (TP, TN, FP Enrolled, FN Silent Dropout) ===", flush=True)
    p_test_gb = best_model.predict_proba(X_test)[:, 1]
    p_test_lr = lr_model.predict_proba(X_test)[:, 1]
    p_val_gb = best_model.predict_proba(X_val)[:, 1]
    p_val_lr = lr_model.predict_proba(X_val)[:, 1]

    # Pilih 4 kasus representatif secara deterministik
    idx_tp = int(np.where((y_test == 1) & (p_test_gb >= 0.92))[0][0])
    idx_tn = int(np.where((y_test == 0) & (y3_test == "Graduate") & (p_test_gb <= 0.035))[0][0])
    idx_fp_enr = int(np.where((y3_test == "Enrolled") & (p_test_gb >= 0.60))[0][0])
    idx_fn_silent = int(np.where((y_test == 1) & (p_test_gb <= 0.12))[0][0])

    case_specs = [
        ("Kasus A: True Positive (Risiko Kritis)", idx_tp),
        ("Kasus B: True Negative (Lulus Stabil)", idx_tn),
        ("Kasus C: False Positive (Enrolled Transisi)", idx_fp_enr),
        ("Kasus D: False Negative (Silent Dropout)", idx_fn_silent),
    ]

    local_cases_summary = []
    fe_test_df = prep.named_steps["feature_engineering"].transform(X_test)
    for title_c, idx_c in case_specs:
        sv = shap_values[idx_c]
        top_idx = np.argsort(np.abs(sv))[::-1][:8]
        top_contribs = [
            {
                "fitur": fnames_base[j],
                "label": clean_feature_label(fnames_raw[j]),
                "shap_log_odds": round(float(sv[j]), 4),
                "nilai_terproses": round(float(X_test_proc[idx_c, j]), 3),
            }
            for j in top_idx
        ]
        row_fe = fe_test_df.iloc[idx_c]
        local_cases_summary.append(
            {
                "judul_kasus": title_c,
                "indeks_test": idx_c,
                "label_asli_3kelas": str(y3_test[idx_c]),
                "label_biner": int(y_test[idx_c]),
                "prob_dropout": round(float(p_test_gb[idx_c]), 4),
                "profil_ringkas": {
                    "usia": int(row_fe["Age at enrollment"]),
                    "spp_lancar": int(row_fe["Tuition fees up to date"]),
                    "debtor": int(row_fe["Debtor"]),
                    "beasiswa": int(row_fe["Scholarship holder"]),
                    "mk_lulus_s1": int(row_fe["Curricular units 1st sem (approved)"]),
                    "mk_lulus_s2": int(row_fe["Curricular units 2nd sem (approved)"]),
                    "nilai_s2": round(float(row_fe["Curricular units 2nd sem (grade)"]), 2),
                    "pass_rate_s2": round(float(row_fe["pass_rate_sem2"]), 3),
                    "failed_units_s2": int(row_fe["failed_units_sem2"]),
                },
                "top_8_shap": top_contribs,
            }
        )

    # ==================== 3. KALIBRASI PROBABILITAS & ZONA KEPERCAYAAN 3-TINGKAT ====================
    print("=== [3/4] Mengevaluasi Kalibrasi Probabilitas (Brier, ECE) & Zona Risiko ===", flush=True)
    calib_summary = {
        "Gradient Boosting (Tuned)": {
            "Val_Brier": round(float(brier_score_loss(y_val, p_val_gb)), 4),
            "Val_ECE": round(compute_ece(y_val, p_val_gb, n_bins=10), 4),
            "Test_Brier": round(float(brier_score_loss(y_test, p_test_gb)), 4),
            "Test_ECE": round(compute_ece(y_test, p_test_gb, n_bins=10), 4),
            "Test_ROCAUC": round(float(roc_auc_score(y_test, p_test_gb)), 4),
        },
        "Logistic Regression (Tuned)": {
            "Val_Brier": round(float(brier_score_loss(y_val, p_val_lr)), 4),
            "Val_ECE": round(compute_ece(y_val, p_val_lr, n_bins=10), 4),
            "Test_Brier": round(float(brier_score_loss(y_test, p_test_lr)), 4),
            "Test_ECE": round(compute_ece(y_test, p_test_lr, n_bins=10), 4),
            "Test_ROCAUC": round(float(roc_auc_score(y_test, p_test_lr)), 4),
        },
    }

    # Verifikasi Zona Risiko 3-Tingkat pada Test Set (n=664)
    zone_bins = [
        ("Zona Hijau: Risiko Rendah (< 0,24)", p_test_gb < th_opt),
        ("Zona Kuning: Pantauan Menengah (0,24–0,49)", (p_test_gb >= th_opt) & (p_test_gb < 0.50)),
        ("Zona Merah: Intervensi Prioritas (≥ 0,50)", p_test_gb >= 0.50),
    ]
    zone_rows = []
    for z_lbl, z_mask in zone_bins:
        n_z = int(np.sum(z_mask))
        do_rate = round(float(np.mean(y_test[z_mask]) * 100), 2) if n_z > 0 else 0.0
        enr_rate = round(float(np.mean(y3_test[z_mask] == "Enrolled") * 100), 2) if n_z > 0 else 0.0
        grad_rate = round(float(np.mean(y3_test[z_mask] == "Graduate") * 100), 2) if n_z > 0 else 0.0
        zone_rows.append(
            {
                "Zona_Risiko": z_lbl,
                "Jumlah_n": n_z,
                "Proporsi_Test_Pct": round(n_z / len(y_test) * 100, 2),
                "Dropout_Aktual_Pct": do_rate,
                "Enrolled_Aktual_Pct": enr_rate,
                "Graduate_Aktual_Pct": grad_rate,
                "Rata_Probabilitas_Model": round(float(np.mean(p_test_gb[z_mask])), 4),
            }
        )
    zone_df = pd.DataFrame(zone_rows)
    zone_df.to_csv(OUTPUT_DIR / "stage10_risk_zones_test.csv", index=False, encoding="utf-8-sig")

    # ==================== 4. VISUALISASI ILMIAH (4 GAMBAR) ====================
    print("=== [4/4] Membuat 4 Visualisasi Ilmiah Interpretabilitas ===", flush=True)
    sns.set_theme(style="whitegrid", font_scale=0.90)

    # GAMBAR 1: Perbandingan 3 Metode Kepentingan Global (Built-in vs Permutation vs Mean |SHAP|)
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.8), dpi=180)
    top_k = 12

    # Panel A: Built-in
    d_bi = global_df.sort_values("Builtin_Importance", ascending=False).head(top_k)
    y_p = np.arange(top_k)
    axes[0].barh(y_p, d_bi["Builtin_Importance"], color=["#E65100" if e else "#1565C0" for e in d_bi["Fitur_Rekayasa_Baru"]], alpha=0.88)
    axes[0].set_yticks(y_p); axes[0].set_yticklabels(d_bi["Label_ID"], fontsize=8.2); axes[0].invert_yaxis()
    axes[0].set_xlim(0, d_bi["Builtin_Importance"].max() * 1.24)
    axes[0].set_xlabel("Kepentingan Impurity (Gain)")
    axes[0].set_title("A. Built-in Feature Importance", fontweight="bold", pad=8)
    for i_v, v in enumerate(d_bi["Builtin_Importance"]):
        axes[0].text(v + 0.005, i_v, f"{v:.3f}", va="center", fontsize=7.6, fontweight="bold")

    # Panel B: Permutation Importance (Test ROC-AUC Drop)
    d_pm = global_df.sort_values("Perm_ROCAUC_Drop_Mean", ascending=False).head(top_k)
    axes[1].barh(
        y_p,
        d_pm["Perm_ROCAUC_Drop_Mean"],
        xerr=d_pm["Perm_ROCAUC_Drop_Std"],
        color=["#E65100" if e else "#2E7D32" for e in d_pm["Fitur_Rekayasa_Baru"]],
        alpha=0.88,
        capsize=3,
    )
    axes[1].set_yticks(y_p); axes[1].set_yticklabels(d_pm["Label_ID"], fontsize=8.2); axes[1].invert_yaxis()
    axes[1].set_xlim(0, (d_pm["Perm_ROCAUC_Drop_Mean"] + d_pm["Perm_ROCAUC_Drop_Std"]).max() * 1.28)
    axes[1].set_xlabel("Penurunan Test ROC-AUC (15 Ulangan)")
    axes[1].set_title("B. Permutation Importance (Model-Agnostic)", fontweight="bold", pad=8)
    for i_v, (v, sd) in enumerate(zip(d_pm["Perm_ROCAUC_Drop_Mean"], d_pm["Perm_ROCAUC_Drop_Std"])):
        axes[1].text(v + sd + 0.001, i_v, f"{v:.4f}", va="center", fontsize=7.6, fontweight="bold")

    # Panel C: Global Mean |SHAP|
    d_sh = global_df.head(top_k)
    axes[2].barh(y_p, d_sh["SHAP_Mean_Abs"], color=["#E65100" if e else "#6A1B9A" for e in d_sh["Fitur_Rekayasa_Baru"]], alpha=0.88)
    axes[2].set_yticks(y_p); axes[2].set_yticklabels(d_sh["Label_ID"], fontsize=8.2); axes[2].invert_yaxis()
    axes[2].set_xlim(0, d_sh["SHAP_Mean_Abs"].max() * 1.24)
    axes[2].set_xlabel("Rata-rata |SHAP| (Skala Log-Odds)")
    axes[2].set_title("C. Global TreeSHAP (Lundberg & Lee, 2017)", fontweight="bold", pad=8)
    for i_v, v in enumerate(d_sh["SHAP_Mean_Abs"]):
        axes[2].text(v + 0.015, i_v, f"{v:.3f}", va="center", fontsize=7.6, fontweight="bold")

    from matplotlib.patches import Patch
    handles_leg = [
        Patch(facecolor="#E65100", label="Fitur Rekayasa Domain Baru (Tahap 5)"),
        Patch(facecolor="#1565C0", label="Fitur Asli / OHE (Built-in)"),
        Patch(facecolor="#2E7D32", label="Fitur Asli / OHE (Permutation)"),
        Patch(facecolor="#6A1B9A", label="Fitur Asli / OHE (SHAP)"),
    ]
    fig.legend(handles=handles_leg, loc="lower center", ncol=4, fontsize=8.4, frameon=True, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(
        "Triangulasi 3 Metode Interpretabilitas Global — Gradient Boosting (Tuned) pada Test Set (n = 664)",
        fontsize=12.0,
        fontweight="bold",
        y=1.00,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig1_path = FIG_DIR / "fig10_1_global_importance_perbandingan.png"
    fig.savefig(fig1_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # GAMBAR 2: SHAP Beeswarm (Custom bersih) & SHAP Dependence Interaksi (pass_rate_sem2 x SPP Lancar)
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 6.0), dpi=180, gridspec_kw={"width_ratios": [1.25, 1.0]})

    top14_idx = [fnames_raw.index(f) for f in global_df.head(14)["Fitur_Terproses"]]
    top14_lbls = list(global_df.head(14)["Label_ID"])
    rng_j = np.random.default_rng(RANDOM_STATE)
    cmap_sh = plt.get_cmap("coolwarm")

    for rank, f_i in enumerate(top14_idx):
        sv_f = shap_values[:, f_i]
        fv = X_test_proc[:, f_i]
        lo_q, hi_q = np.percentile(fv, [2, 98])
        fv_norm = np.clip((fv - lo_q) / (hi_q - lo_q + 1e-9), 0.0, 1.0)
        jitter = rng_j.normal(0.0, 0.14, size=len(sv_f))
        sc_b = axes[0].scatter(sv_f, np.full_like(sv_f, rank) + jitter, c=fv_norm, cmap=cmap_sh, s=11, alpha=0.68, linewidths=0)
    axes[0].axvline(0.0, color="#222222", linestyle="--", linewidth=1.1)
    axes[0].set_yticks(np.arange(len(top14_idx)))
    axes[0].set_yticklabels(top14_lbls, fontsize=8.4)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Nilai SHAP (Dampak terhadap Log-Odds Risiko Dropout)")
    axes[0].set_title("SHAP Summary (Beeswarm): Arah & Besaran Pengaruh Top 14 Fitur", fontweight="bold", pad=8)
    cbar_b = fig.colorbar(sc_b, ax=axes[0], shrink=0.75, pad=0.02)
    cbar_b.set_ticks([0.0, 1.0])
    cbar_b.set_ticklabels(["Rendah", "Tinggi"])
    cbar_b.set_label("Nilai Fitur")

    # Panel kanan: Interaksi SHAP pass_rate_sem2 vs Status SPP Lancar
    idx_pr2 = fnames_base.index("pass_rate_sem2")
    pr2_raw = fe_test_df["pass_rate_sem2"].values
    spp_raw = fe_test_df["Tuition fees up to date"].values
    sv_pr2 = shap_values[:, idx_pr2]

    mask_spp1 = spp_raw == 1
    mask_spp0 = spp_raw == 0
    axes[1].scatter(pr2_raw[mask_spp1], sv_pr2[mask_spp1], color="#1565C0", alpha=0.65, s=24, label="SPP Lancar (1)", edgecolor="white", linewidth=0.3)
    axes[1].scatter(pr2_raw[mask_spp0], sv_pr2[mask_spp0], color="#C62828", alpha=0.88, s=34, marker="^", label="SPP Tidak Lancar (0)", edgecolor="white", linewidth=0.3)
    axes[1].axhline(0.0, color="#222222", linestyle="--", linewidth=1.1)
    axes[1].set_xlabel("Rasio Kelulusan Mata Kuliah Semester 2 (pass_rate_sem2)")
    axes[1].set_ylabel("Nilai SHAP untuk pass_rate_sem2 (Log-Odds)")
    axes[1].set_title("SHAP Dependence: Efek Non-Linear Rasio Lulus Sem. 2 × SPP", fontweight="bold", pad=8)
    axes[1].legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.suptitle(
        "Analisis SHAP Global: Arah Pengaruh Fitur dan Efek Non-Linear terhadap Risiko Putus Studi",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig2_path = FIG_DIR / "fig10_2_shap_beeswarm_dan_interaksi.png"
    fig.savefig(fig2_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # GAMBAR 3: Penjelasan SHAP Lokal untuk 4 Studi Kasus Kontras (TP, TN, FP Enrolled, FN Silent Dropout)
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.2), dpi=180)
    for ax, c_info in zip(axes.flat, local_cases_summary):
        contribs = c_info["top_8_shap"]
        lbls_c = [x["label"] for x in contribs]
        vals_c = [x["shap_log_odds"] for x in contribs]
        clrs_c = ["#C62828" if v > 0 else "#1565C0" for v in vals_c]
        yc = np.arange(len(lbls_c))
        ax.barh(yc, vals_c, color=clrs_c, alpha=0.88, edgecolor="#333333", linewidth=0.4)
        ax.axvline(0.0, color="#222222", linewidth=1.0)
        ax.set_yticks(yc)
        ax.set_yticklabels(lbls_c, fontsize=8.3)
        ax.invert_yaxis()
        max_abs_c = max(abs(v) for v in vals_c) * 1.32
        ax.set_xlim(-max_abs_c, max_abs_c)
        ax.set_xlabel("Kontribusi SHAP (Log-Odds: Merah = Naikkan Risiko, Biru = Turunkan)")
        prof = c_info["profil_ringkas"]
        ax.set_title(
            f"{c_info['judul_kasus']}\nAsli: {c_info['label_asli_3kelas']} | Pred p(DO) = {c_info['prob_dropout']:.3f} | "
            f"SPP={prof['spp_lancar']}, Lulus S2={prof['mk_lulus_s2']}, Nilai S2={prof['nilai_s2']}",
            fontweight="bold",
            fontsize=9.2,
            pad=8,
        )
        for i_v, v in enumerate(vals_c):
            dx = 0.03 * max_abs_c if v >= 0 else -0.03 * max_abs_c
            ha = "left" if v >= 0 else "right"
            ax.text(v + dx, i_v, f"{v:+.2f}", va="center", ha=ha, fontsize=7.8, fontweight="bold")

    fig.suptitle(
        f"Penjelasan SHAP Lokal pada 4 Kasus Kontras Test Set (Nilai Dasar E[f(x)] = {base_val:.3f} Log-Odds)",
        fontsize=12.2,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig3_path = FIG_DIR / "fig10_3_shap_lokal_4_kasus_error.png"
    fig.savefig(fig3_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # GAMBAR 4: Kalibrasi Probabilitas (Reliability Diagram) & Verifikasi 3 Zona Kepercayaan Risiko
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=180, gridspec_kw={"width_ratios": [1.0, 1.15]})

    pt_gb, pp_gb = calibration_curve(y_test, p_test_gb, n_bins=10, strategy="uniform")
    pt_lr, pp_lr = calibration_curve(y_test, p_test_lr, n_bins=10, strategy="uniform")
    axes[0].plot([0, 1], [0, 1], color="#444444", linestyle="--", linewidth=1.3, label="Kalibrasi Sempurna (y = x)")
    axes[0].plot(
        pp_gb,
        pt_gb,
        marker="o",
        linewidth=2.2,
        color="#C62828",
        label=f"Gradient Boosting (Brier={calib_summary['Gradient Boosting (Tuned)']['Test_Brier']:.4f}, ECE={calib_summary['Gradient Boosting (Tuned)']['Test_ECE']:.4f})",
    )
    axes[0].plot(
        pp_lr,
        pt_lr,
        marker="s",
        linewidth=2.0,
        color="#1565C0",
        label=f"Logistic Regression (Brier={calib_summary['Logistic Regression (Tuned)']['Test_Brier']:.4f}, ECE={calib_summary['Logistic Regression (Tuned)']['Test_ECE']:.4f})",
    )
    axes[0].set_xlabel("Rata-rata Probabilitas Prediksi Model")
    axes[0].set_ylabel("Proporsi Aktual Mahasiswa Dropout")
    axes[0].set_title("Kurva Kalibrasi Probabilitas (Test Set, n = 664)", fontweight="bold", pad=8)
    axes[0].legend(loc="upper left", fontsize=7.8, frameon=True)

    # Panel kanan: Komposisi Aktual 3 Kelas pada 3 Zona Risiko Operasional Dashboard
    x_z = np.arange(len(zone_df))
    z_short = [
        f"Zona Hijau (<0,24)\n(n={zone_df.loc[0, 'Jumlah_n']})",
        f"Zona Kuning (0,24–0,49)\n(n={zone_df.loc[1, 'Jumlah_n']})",
        f"Zona Merah (≥0,50)\n(n={zone_df.loc[2, 'Jumlah_n']})",
    ]
    do_z = zone_df["Dropout_Aktual_Pct"].values
    enr_z = zone_df["Enrolled_Aktual_Pct"].values
    grad_z = zone_df["Graduate_Aktual_Pct"].values

    axes[1].bar(x_z, do_z, width=0.52, color="#C62828", label="Aktual: Dropout")
    axes[1].bar(x_z, enr_z, width=0.52, bottom=do_z, color="#EF6C00", label="Aktual: Enrolled (Transisi)")
    axes[1].bar(x_z, grad_z, width=0.52, bottom=do_z + enr_z, color="#2E7D32", label="Aktual: Graduate")
    axes[1].set_xticks(x_z)
    axes[1].set_xticklabels(z_short, fontsize=8.6)
    axes[1].set_ylabel("Komposisi Aktual Mahasiswa (%)")
    axes[1].set_ylim(0, 114)
    axes[1].set_title("Validasi Empiris 3 Zona Kepercayaan Risiko (Test Set)", fontweight="bold", pad=8)
    axes[1].legend(loc="upper center", ncol=3, fontsize=8.0, frameon=True)
    for i_z in range(len(zone_df)):
        if do_z[i_z] >= 6:
            axes[1].text(i_z, do_z[i_z] / 2, f"{do_z[i_z]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        else:
            axes[1].text(i_z, do_z[i_z] / 2, f"{do_z[i_z]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=7.4)
        if enr_z[i_z] >= 7:
            axes[1].text(i_z, do_z[i_z] + enr_z[i_z] / 2, f"{enr_z[i_z]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.3)
        if grad_z[i_z] >= 7:
            axes[1].text(i_z, do_z[i_z] + enr_z[i_z] + grad_z[i_z] / 2, f"{grad_z[i_z]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)

    fig.suptitle(
        "Evaluasi Kepercayaan Prediksi: Kalibrasi Probabilitas dan Stratifikasi Zona Intervensi",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig4_path = FIG_DIR / "fig10_4_kalibrasi_dan_zona_kepercayaan.png"
    fig.savefig(fig4_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "model_interpreted": metadata["best_model_name"],
        "shap_base_value_log_odds": round(base_val, 5),
        "shap_max_additivity_error": max_shap_additivity_err,
        "top_10_global_triangulation": global_df.head(10).to_dict(orient="records"),
        "top_10_raw_permutation_importance": perm_raw_df.head(10).to_dict(orient="records"),
        "local_4_cases": local_cases_summary,
        "calibration_metrics": calib_summary,
        "risk_zones_test_validation": zone_rows,
        "artifacts": {
            "global_csv": str(OUTPUT_DIR / "stage10_global_interpretability.csv"),
            "perm_raw_csv": str(OUTPUT_DIR / "stage10_permutation_raw_features.csv"),
            "risk_zones_csv": str(OUTPUT_DIR / "stage10_risk_zones_test.csv"),
            "figures": [str(fig1_path), str(fig2_path), str(fig3_path), str(fig4_path)],
        },
    }
    (OUTPUT_DIR / "stage10_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== TAHAP 10 SELESAI ===")
    print("Top 10 Global SHAP + Built-in + Permutation:")
    print(global_df[["Nama_Fitur", "Fitur_Rekayasa_Baru", "Builtin_Importance", "Perm_ROCAUC_Drop_Mean", "SHAP_Mean_Abs"]].head(10).to_string(index=False))
    print("\nTop 8 Raw-Feature Permutation Importance (Pipeline Penuh):")
    print(perm_raw_df.head(8).to_string(index=False))
    print("\nKalibrasi Probabilitas:", json.dumps(calib_summary, indent=2))
    print("\nValidasi 3 Zona Risiko (Test Set):")
    print(zone_df.to_string(index=False))


if __name__ == "__main__":
    main()
