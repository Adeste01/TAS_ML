"""
Tahap 5 — Data Preprocessing dan Feature Engineering
Proyek TAS BD003 – Machine Learning / RPS MR-446 (S2 Sains Data, FSM UKSW)

Skrip ini mengeksekusi dan memverifikasi seluruh tahapan prapemrosesan bebas kebocoran data:
1. Pembagian data Stratified 70% Train / 15% Validation / 15% Test berdasarkan 3 kelas asli.
2. Audit otomatis pencegahan data leakage (0 irisan indeks; fit HANYA pada X_train).
3. Pembangunan & evaluasi dampak bertahap pada Validation Set (X_test tetap TERKUNCI):
   - Skenario A: 36 fitur mentah tanpa OHE nominal (baseline perlakuan mentah + scaling).
   - Skenario B: 36 fitur + OneHotEncoder(min_frequency=20) untuk 9 fitur nominal + log1p + StandardScaler.
   - Skenario C: Skenario B + 12 Fitur Rekayasa Domain Pendidikan Tinggi.
   - Skenario D: Skenario C + Seleksi Fitur (Mutual Information / L1-Logistic pada X_train).
4. Penyimpanan dataset terproses (train/val/test), split_indices.json, pipeline joblib,
   peringkat seleksi fitur, ringkasan JSON, dan 2 visualisasi ilmiah berbahasa Indonesia.
"""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectFromModel, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from preprocessing import (
    ALL_ENGINEERED_COLS,
    PROJECT_ROOT,
    RANDOM_STATE,
    build_preprocessor,
    create_stratified_splits,
    load_raw_dataset,
)


PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"


def eval_binary(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1_Score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
        "PR_AUC": round(float(average_precision_score(y_true, y_prob)), 4),
    }


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Muat data mentah (read-only) & buat partisi konsisten 70/15/15
    X_all, y_bin_all, y_3c_all = load_raw_dataset()
    splits = create_stratified_splits(X_all, y_bin_all, y_3c_all, random_state=RANDOM_STATE)

    train_idx, val_idx, test_idx = splits["train"], splits["val"], splits["test"]

    # Audit kebocoran partisi (0 irisan & tepat mencakup 100% observasi)
    assert len(set(train_idx) & set(val_idx)) == 0
    assert len(set(train_idx) & set(test_idx)) == 0
    assert len(set(val_idx) & set(test_idx)) == 0
    assert len(train_idx) + len(val_idx) + len(test_idx) == len(X_all)

    split_path = PROCESSED_DIR / "split_indices.json"
    split_path.write_text(
        json.dumps(
            {
                "random_state": RANDOM_STATE,
                "strategy": "Stratified 70/15/15 pada Target 3 kelas asli (Graduate, Dropout, Enrolled)",
                "counts": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
                "train": train_idx.tolist(),
                "val": val_idx.tolist(),
                "test": test_idx.tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    X_train_raw = X_all.iloc[train_idx].reset_index(drop=True)
    X_val_raw = X_all.iloc[val_idx].reset_index(drop=True)
    X_test_raw = X_all.iloc[test_idx].reset_index(drop=True)

    y_train = y_bin_all.iloc[train_idx].reset_index(drop=True)
    y_val = y_bin_all.iloc[val_idx].reset_index(drop=True)
    y_test = y_bin_all.iloc[test_idx].reset_index(drop=True)

    y3_train = y_3c_all.iloc[train_idx].reset_index(drop=True)
    y3_val = y_3c_all.iloc[val_idx].reset_index(drop=True)
    y3_test = y_3c_all.iloc[test_idx].reset_index(drop=True)

    # Ringkasan proporsi stratifikasi
    split_balance = {}
    for name, yb, y3 in [("Train (70%)", y_train, y3_train), ("Validation (15%)", y_val, y3_val), ("Test (15%)", y_test, y3_test)]:
        vc3 = y3.value_counts(normalize=True) * 100
        split_balance[name] = {
            "n": int(len(yb)),
            "dropout_pct": round(float(yb.mean() * 100), 2),
            "graduate_pct": round(float(vc3.get("Graduate", 0.0)), 2),
            "enrolled_pct": round(float(vc3.get("Enrolled", 0.0)), 2),
        }

    # 2. Fit Pipeline Utama (Skenario C: OHE min_freq=20 + log1p + StandardScaler + 12 Fitur Domain)
    # FIT HANYA PADA X_train_raw!
    main_preprocessor = build_preprocessor(
        input_columns=list(X_train_raw.columns),
        use_feature_engineering=True,
        encode_nominal=True,
        min_frequency=20,
        scale_numeric=True,
    )
    X_train_proc = main_preprocessor.fit_transform(X_train_raw)
    X_val_proc = main_preprocessor.transform(X_val_raw)
    X_test_proc = main_preprocessor.transform(X_test_raw)

    feature_names = list(main_preprocessor.named_steps["column_transform"].get_feature_names_out())

    # Verifikasi matematis anti-leakage: fitur ter-standardisasi memiliki mean ≈ 0 & std ≈ 1 pada Train, TIDAK identik 0 pada Val/Test
    scaled_indices = [i for i, fn in enumerate(feature_names) if fn.startswith("num_")]
    train_scaled_mean_abs_max = float(np.max(np.abs(X_train_proc[:, scaled_indices].mean(axis=0))))
    val_scaled_mean_abs_max = float(np.max(np.abs(X_val_proc[:, scaled_indices].mean(axis=0))))
    test_scaled_mean_abs_max = float(np.max(np.abs(X_test_proc[:, scaled_indices].mean(axis=0))))

    assert train_scaled_mean_abs_max < 1e-12, "StandardScaler harus tepat berpusat di 0 pada X_train!"
    assert not np.isnan(X_train_proc).any() and not np.isnan(X_val_proc).any() and not np.isnan(X_test_proc).any()

    # Simpan dataset terproses (Luaran Wajib #3) & objek preprocessor
    def save_processed_df(mat: np.ndarray, yb: pd.Series, y3: pd.Series, path: Path) -> None:
        df_out = pd.DataFrame(mat, columns=feature_names)
        df_out["target_dropout"] = yb.values
        df_out["Target_3class"] = y3.values
        df_out.to_csv(path, index=False, encoding="utf-8-sig")

    save_processed_df(X_train_proc, y_train, y3_train, PROCESSED_DIR / "train_processed.csv")
    save_processed_df(X_val_proc, y_val, y3_val, PROCESSED_DIR / "val_processed.csv")
    save_processed_df(X_test_proc, y_test, y3_test, PROCESSED_DIR / "test_processed.csv")

    preprocessor_path = MODELS_DIR / "preprocessor_stage05.joblib"
    joblib.dump(main_preprocessor, preprocessor_path)

    # 3. Analisis Seleksi Fitur (DIHITUNG HANYA PADA X_train_proc — 0 leakage dari Val/Test!)
    mi_scores = mutual_info_classif(X_train_proc, y_train.values, random_state=RANDOM_STATE)
    f_scores, f_pvals = f_classif(X_train_proc, y_train.values)
    f_scores = np.nan_to_num(f_scores, nan=0.0)

    l1_selector_model = LogisticRegression(
        C=0.2,
        l1_ratio=1.0,
        solver="saga",
        max_iter=3000,
        random_state=RANDOM_STATE,
    )
    l1_selector_model.fit(X_train_proc, y_train.values)
    l1_abs_coef = np.abs(l1_selector_model.coef_[0])

    fs_rows = []
    for fname, mi, fval, fp, l1c in zip(feature_names, mi_scores, f_scores, f_pvals, l1_abs_coef):
        clean_base = fname.split("__", 1)[-1]
        is_eng = clean_base in ALL_ENGINEERED_COLS
        fs_rows.append(
            {
                "Fitur_Terproses": fname,
                "Nama_Ringkas": clean_base,
                "Fitur_Rekayasa_Baru": is_eng,
                "Mutual_Info_Train": round(float(mi), 5),
                "ANOVA_F_Train": round(float(fval), 3),
                "ANOVA_p": float(fp),
                "L1_Abs_Coef_Train": round(float(l1c), 5),
                "Terpilih_L1": bool(l1c > 1e-4),
            }
        )
    fs_df = pd.DataFrame(fs_rows).sort_values("Mutual_Info_Train", ascending=False)
    fs_csv_path = OUTPUT_DIR / "stage05_feature_selection.csv"
    fs_df.to_csv(fs_csv_path, index=False, encoding="utf-8-sig")

    # 4. Evaluasi Diagnostik Dampak Setiap Perlakuan pada VALIDATION SET (Test Set TIDAK DISENTUH!)
    # Menggunakan model diagnostik seragam: LogisticRegression(C=1.0, max_iter=2000, random_state=42)
    diag_results = []

    scenarios = [
        ("A. 36 Fitur Mentah (Tanpa OHE Nominal, Hanya Scaling)", False, False),
        ("B. 36 Fitur + OHE Nominal (min_freq=20) + log1p + Scaling", False, True),
        ("C. Skenario B + 12 Fitur Rekayasa Domain (Pipeline Penuh)", True, True),
    ]
    for label, use_fe, use_ohe in scenarios:
        prep = build_preprocessor(
            input_columns=list(X_train_raw.columns),
            use_feature_engineering=use_fe,
            encode_nominal=use_ohe,
            min_frequency=20,
            scale_numeric=True,
        )
        Xtr = prep.fit_transform(X_train_raw)
        Xva = prep.transform(X_val_raw)
        clf = LogisticRegression(C=1.0, max_iter=2000, random_state=RANDOM_STATE)
        clf.fit(Xtr, y_train.values)
        val_prob = clf.predict_proba(Xva)[:, 1]
        metrics = eval_binary(y_val.values, val_prob)
        diag_results.append(
            {
                "Skenario_Perlakuan": label,
                "Jumlah_Fitur": int(Xtr.shape[1]),
                **metrics,
            }
        )

    # Skenario D1: Seleksi Fitur L1 (koefisien non-nol dari L1 C=0.2, fit pada X_train)
    sel_l1 = SelectFromModel(l1_selector_model, prefit=True, threshold=1e-4)
    Xtr_l1 = sel_l1.transform(X_train_proc)
    Xva_l1 = sel_l1.transform(X_val_proc)
    clf_l1 = LogisticRegression(C=1.0, max_iter=2000, random_state=RANDOM_STATE)
    clf_l1.fit(Xtr_l1, y_train.values)
    diag_results.append(
        {
            "Skenario_Perlakuan": "D1. Pipeline Penuh + Seleksi Fitur L1 (Embedded, Train Only)",
            "Jumlah_Fitur": int(Xtr_l1.shape[1]),
            **eval_binary(y_val.values, clf_l1.predict_proba(Xva_l1)[:, 1]),
        }
    )

    # Skenario D2: Seleksi Fitur Top-35 Mutual Information (fit pada X_train)
    top_k = 35
    top_mi_idx = np.argsort(mi_scores)[::-1][:top_k]
    clf_mi = LogisticRegression(C=1.0, max_iter=2000, random_state=RANDOM_STATE)
    clf_mi.fit(X_train_proc[:, top_mi_idx], y_train.values)
    diag_results.append(
        {
            "Skenario_Perlakuan": f"D2. Pipeline Penuh + Seleksi Top-{top_k} Mutual Information (Train Only)",
            "Jumlah_Fitur": int(top_k),
            **eval_binary(y_val.values, clf_mi.predict_proba(X_val_proc[:, top_mi_idx])[:, 1]),
        }
    )

    impact_df = pd.DataFrame(diag_results)
    impact_csv_path = OUTPUT_DIR / "stage05_preprocessing_impact.csv"
    impact_df.to_csv(impact_csv_path, index=False, encoding="utf-8-sig")

    # Audit reduksi dimensi OHE berkat min_frequency=20 (dibanding OHE tanpa batas frekuensi pada X_train)
    prep_ohe_full = build_preprocessor(
        input_columns=list(X_train_raw.columns),
        use_feature_engineering=True,
        encode_nominal=True,
        min_frequency=None,
        scale_numeric=True,
    )
    dim_without_min_freq = int(prep_ohe_full.fit_transform(X_train_raw).shape[1])
    dim_with_min_freq = int(X_train_proc.shape[1])

    # ==================== VISUALISASI ILMIAH (2 GAMBAR) ====================
    sns.set_theme(style="whitegrid", font_scale=0.93)

    # GAMBAR 1: Top 15 Fitur berdasarkan Mutual Information & Top 15 Koefisien L1 (Menyoroti Fitur Rekayasa Baru)
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 6.2), dpi=180)

    top15_mi = fs_df.head(15).copy()
    colors_mi = ["#E65100" if eng else "#1565C0" for eng in top15_mi["Fitur_Rekayasa_Baru"]]
    y1 = np.arange(len(top15_mi))
    axes[0].barh(y1, top15_mi["Mutual_Info_Train"], color=colors_mi, alpha=0.88, edgecolor="#333333", linewidth=0.5)
    axes[0].set_yticks(y1)
    axes[0].set_yticklabels(top15_mi["Nama_Ringkas"], fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, top15_mi["Mutual_Info_Train"].max() * 1.22)
    axes[0].set_xlabel("Skor Mutual Information (Data Latih)")
    axes[0].set_title("Top 15 Fitur Berdasarkan Mutual Information", fontweight="bold", pad=8)
    for idx_b, val in enumerate(top15_mi["Mutual_Info_Train"]):
        axes[0].text(val + 0.004, idx_b, f"{val:.4f}", va="center", fontsize=8.0, fontweight="bold")

    top15_l1 = fs_df.sort_values("L1_Abs_Coef_Train", ascending=False).head(15).copy()
    colors_l1 = ["#E65100" if eng else "#2E7D32" for eng in top15_l1["Fitur_Rekayasa_Baru"]]
    y2 = np.arange(len(top15_l1))
    axes[1].barh(y2, top15_l1["L1_Abs_Coef_Train"], color=colors_l1, alpha=0.88, edgecolor="#333333", linewidth=0.5)
    axes[1].set_yticks(y2)
    axes[1].set_yticklabels(top15_l1["Nama_Ringkas"], fontsize=8.5)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, top15_l1["L1_Abs_Coef_Train"].max() * 1.22)
    axes[1].set_xlabel("|Koefisien| Regresi Logistik L1 (C = 0,2; Data Latih)")
    axes[1].set_title("Top 15 Fitur Berdasarkan Seleksi Embedded L1", fontweight="bold", pad=8)
    for idx_b, val in enumerate(top15_l1["L1_Abs_Coef_Train"]):
        axes[1].text(val + 0.02, idx_b, f"{val:.3f}", va="center", fontsize=8.0, fontweight="bold")

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#E65100", edgecolor="#333333", label="Fitur Rekayasa Domain Baru (Tahap 5)"),
        Patch(facecolor="#1565C0", edgecolor="#333333", label="Fitur Asli / OHE (Panel Kiri)"),
        Patch(facecolor="#2E7D32", edgecolor="#333333", label="Fitur Asli / OHE (Panel Kanan)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=True, fontsize=8.8, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        "Peringkat Seleksi Fitur pada Data Latih (N_train = 3.096) — Kontribusi Fitur Rekayasa Domain",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0.05, 1, 0.96])
    fig1_path = FIG_DIR / "fig05_1_feature_engineering_dan_seleksi.png"
    fig.savefig(fig1_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # GAMBAR 2: Verifikasi Stratifikasi Split & Dampak Bertahap Preprocessing pada Validation Set
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=180, gridspec_kw={"width_ratios": [1.0, 1.35]})

    split_names = list(split_balance.keys())
    g_vals = [split_balance[k]["graduate_pct"] for k in split_names]
    d_vals = [split_balance[k]["dropout_pct"] for k in split_names]
    e_vals = [split_balance[k]["enrolled_pct"] for k in split_names]
    x_s = np.arange(len(split_names))
    axes[0].bar(x_s, g_vals, width=0.52, label="Graduate", color="#2E7D32")
    axes[0].bar(x_s, d_vals, width=0.52, bottom=g_vals, label="Dropout (Positif)", color="#C62828")
    axes[0].bar(x_s, e_vals, width=0.52, bottom=np.array(g_vals) + np.array(d_vals), label="Enrolled", color="#EF6C00")
    axes[0].set_xticks(x_s)
    axes[0].set_xticklabels([f"{k}\n(n={split_balance[k]['n']:,})" for k in split_names], fontsize=8.8)
    axes[0].set_ylabel("Proporsi Kelas (%)")
    axes[0].set_ylim(0, 114)
    axes[0].set_title("Verifikasi Stratifikasi Partisi 70 / 15 / 15", fontweight="bold", pad=8)
    axes[0].legend(loc="upper center", ncol=3, fontsize=8.0, frameon=True)
    for i_x in range(len(split_names)):
        axes[0].text(i_x, g_vals[i_x] / 2, f"{g_vals[i_x]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        axes[0].text(i_x, g_vals[i_x] + d_vals[i_x] / 2, f"{d_vals[i_x]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        axes[0].text(i_x, g_vals[i_x] + d_vals[i_x] + e_vals[i_x] / 2, f"{e_vals[i_x]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)

    # Panel kanan: Dampak bertahap preprocessing pada Validation set (ROC-AUC, PR-AUC, F1, Recall)
    short_scen = [
        f"A. Mentah\n({impact_df.loc[0, 'Jumlah_Fitur']} ftr)",
        f"B. +OHE & log1p\n({impact_df.loc[1, 'Jumlah_Fitur']} ftr)",
        f"C. +12 FE Domain\n({impact_df.loc[2, 'Jumlah_Fitur']} ftr)",
        f"D1. +Sel. L1\n({impact_df.loc[3, 'Jumlah_Fitur']} ftr)",
        f"D2. +Top-35 MI\n({impact_df.loc[4, 'Jumlah_Fitur']} ftr)",
    ]
    x_m = np.arange(len(short_scen))
    metrics_plot = [("ROC_AUC", "ROC-AUC", "#1565C0", "o"), ("PR_AUC", "PR-AUC", "#2E7D32", "s"), ("F1_Score", "F1-Score", "#E65100", "^"), ("Recall", "Recall", "#C62828", "D")]
    for col_m, lbl_m, clr_m, mk_m in metrics_plot:
        vals_m = impact_df[col_m].values
        axes[1].plot(x_m, vals_m, marker=mk_m, linewidth=2.0, markersize=6.5, color=clr_m, label=lbl_m)
        for xi, yi in zip(x_m, vals_m):
            offset_y = 0.012 if col_m in ("ROC_AUC", "F1_Score") else -0.015
            axes[1].text(xi, yi + offset_y, f"{yi:.3f}", ha="center", va="center", fontsize=7.6, color=clr_m, fontweight="bold")
    axes[1].set_xticks(x_m)
    axes[1].set_xticklabels(short_scen, fontsize=8.3)
    axes[1].set_ylabel("Skor Evaluasi pada Validation Set (n = 664)")
    axes[1].set_ylim(0.60, 0.96)
    axes[1].set_title("Dampak Bertahap Prapemrosesan, FE, dan Seleksi Fitur (Diagnostik LR)", fontweight="bold", pad=8)
    axes[1].legend(loc="upper center", ncol=4, fontsize=8.0, frameon=True)

    fig.suptitle(
        "Verifikasi Partisi Bebas Leakage dan Dampak Perlakuan Data terhadap Performa Validasi",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig2_path = FIG_DIR / "fig05_2_dampak_preprocessing_dan_split.png"
    fig.savefig(fig2_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "split_balance": split_balance,
        "dimensions": {
            "raw_features": int(X_train_raw.shape[1]),
            "engineered_added": len(ALL_ENGINEERED_COLS),
            "after_ohe_without_min_frequency": dim_without_min_freq,
            "after_ohe_with_min_frequency_20": dim_with_min_freq,
            "l1_selected_features": int(Xtr_l1.shape[1]),
            "top_mi_selected_features": int(top_k),
        },
        "leakage_audit": {
            "train_val_test_disjoint": True,
            "test_set_locked_untouched_for_selection": True,
            "train_scaled_max_abs_mean": round(train_scaled_mean_abs_max, 15),
            "val_scaled_max_abs_mean": round(val_scaled_mean_abs_max, 5),
            "test_scaled_max_abs_mean": round(test_scaled_mean_abs_max, 5),
            "any_nan_after_pipeline": False,
        },
        "preprocessing_impact_validation": diag_results,
        "top_10_features_by_mi": fs_df.head(10).to_dict(orient="records"),
        "top_10_features_by_l1": fs_df.sort_values("L1_Abs_Coef_Train", ascending=False).head(10).to_dict(orient="records"),
        "artifacts": {
            "split_indices": str(split_path),
            "preprocessor_joblib": str(preprocessor_path),
            "train_processed": str(PROCESSED_DIR / "train_processed.csv"),
            "val_processed": str(PROCESSED_DIR / "val_processed.csv"),
            "test_processed": str(PROCESSED_DIR / "test_processed.csv"),
            "feature_selection_csv": str(fs_csv_path),
            "impact_csv": str(impact_csv_path),
            "figures": [str(fig1_path), str(fig2_path)],
        },
    }
    summary_path = OUTPUT_DIR / "stage05_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== RINGKASAN EKSEKUSI TAHAP 5: PREPROCESSING & FEATURE ENGINEERING ===")
    print("1. Partisi Stratified 70/15/15:", json.dumps(split_balance, indent=2))
    print(f"2. Dimensi: 36 asli -> +12 FE -> {dim_without_min_freq} (tanpa min_freq) -> {dim_with_min_freq} (dengan min_frequency=20)")
    print(f"3. Audit Leakage: max|mean(Train_scaled)|={train_scaled_mean_abs_max:.2e}, Val={val_scaled_mean_abs_max:.4f}, Test={test_scaled_mean_abs_max:.4f}")
    print("\n4. Dampak Bertahap pada Validation Set (Diagnostik Logistic Regression):")
    print(impact_df.to_string(index=False))
    print("\n5. Top 10 Fitur berdasarkan Mutual Information (Data Latih):")
    print(fs_df[["Nama_Ringkas", "Fitur_Rekayasa_Baru", "Mutual_Info_Train", "L1_Abs_Coef_Train"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
