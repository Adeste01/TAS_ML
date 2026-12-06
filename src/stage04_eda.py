"""
Tahap 4 — Exploratory Data Analysis (EDA)
Proyek TAS BD003 – Machine Learning / RPS MR-446 (S2 Sains Data, FSM UKSW)

Skrip ini melaksanakan analisis eksploratif menyeluruh pada data mentah UCI ID 697
(tanpa memodifikasi berkas asli di data/raw/):
1. Statistik deskriptif lengkap (mean, median, std, Q1, Q3, IQR, min, max, skewness, kurtosis).
2. Analisis missing values eksplisit & nilai nol bersyarat (implicit/structural zero).
3. Analisis outlier metode IQR (1,5 x IQR) dan Z-score (|z| > 3) serta analisis domain.
4. Analisis distribusi dan uji signifikansi Mann-Whitney U antara Dropout vs Non-Dropout.
5. Analisis korelasi (Pearson & Spearman), korelasi terhadap target, dan multikolinearitas (|r| >= 0.70).
6. Analisis ketidakseimbangan kelas dan tingkat dropout lintas variabel kunci & sub-kelompok Enrolled.
7. Pembuatan 4 visualisasi ilmiah berbahasa Indonesia (disimpan di outputs/figures/).
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_CSV_PATH = PROJECT_ROOT / "data" / "raw" / "data.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"

# Definisi kelompok fitur berdasarkan pemetaan semantik Tahap 3
NOMINAL_COLS = [
    "Marital status",
    "Application mode",
    "Course",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
]

BINARY_COLS = [
    "Daytime/evening attendance",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International",
]

NUMERIC_COLS = [
    "Application order",
    "Previous qualification (grade)",
    "Admission grade",
    "Age at enrollment",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RAW_CSV_PATH, sep=";", encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    df["target_dropout"] = (df["Target"] == "Dropout").astype(int)

    n_rows = len(df)

    # 1. Statistik Deskriptif Lengkap untuk fitur numerik
    desc_rows = []
    outlier_rows = []
    for col in NUMERIC_COLS:
        s = df[col]
        q1 = float(s.quantile(0.25))
        med = float(s.quantile(0.50))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        mean = float(s.mean())
        std = float(s.std(ddof=1))
        skew = float(s.skew())
        kurt = float(s.kurtosis())
        min_v = float(s.min())
        max_v = float(s.max())
        zero_cnt = int((s == 0).sum())
        zero_pct = round(zero_cnt / n_rows * 100, 2)

        # Uji Mann-Whitney U: Dropout (1) vs Non-Dropout (0)
        g1 = df.loc[df["target_dropout"] == 1, col]
        g0 = df.loc[df["target_dropout"] == 0, col]
        u_stat, p_val = stats.mannwhitneyu(g1, g0, alternative="two-sided")

        desc_rows.append(
            {
                "Fitur": col,
                "Mean": round(mean, 3),
                "Median": round(med, 3),
                "Std": round(std, 3),
                "Q1": round(q1, 3),
                "Q3": round(q3, 3),
                "IQR": round(iqr, 3),
                "Min": round(min_v, 3),
                "Maks": round(max_v, 3),
                "Skewness": round(skew, 3),
                "Kurtosis": round(kurt, 3),
                "Nol_Count": zero_cnt,
                "Nol_Pct": zero_pct,
                "Mean_Dropout": round(float(g1.mean()), 3),
                "Median_Dropout": round(float(g1.median()), 3),
                "Mean_NonDropout": round(float(g0.mean()), 3),
                "Median_NonDropout": round(float(g0.median()), 3),
                "MannWhitney_p": float(p_val),
            }
        )

        # Deteksi Outlier: IQR & Z-score
        lower_iqr = q1 - 1.5 * iqr
        upper_iqr = q3 + 1.5 * iqr
        n_low = int((s < lower_iqr).sum())
        n_high = int((s > upper_iqr).sum())
        n_iqr_out = n_low + n_high
        pct_iqr_out = round(n_iqr_out / n_rows * 100, 2)

        z_scores = np.abs((s - mean) / std) if std > 0 else np.zeros(n_rows)
        n_z_out = int((z_scores > 3.0).sum())
        pct_z_out = round(n_z_out / n_rows * 100, 2)

        # Rate dropout pada outlier vs non-outlier (untuk mengevaluasi apakah outlier informatif!)
        is_out = (s < lower_iqr) | (s > upper_iqr)
        dr_out = round(float(df.loc[is_out, "target_dropout"].mean() * 100), 2) if n_iqr_out > 0 else None
        dr_in = round(float(df.loc[~is_out, "target_dropout"].mean() * 100), 2)

        outlier_rows.append(
            {
                "Fitur": col,
                "Batas_Bawah_IQR": round(lower_iqr, 3),
                "Batas_Atas_IQR": round(upper_iqr, 3),
                "Outlier_Bawah": n_low,
                "Outlier_Atas": n_high,
                "Total_Outlier_IQR": n_iqr_out,
                "Persen_Outlier_IQR": pct_iqr_out,
                "Total_Outlier_Z3": n_z_out,
                "Persen_Outlier_Z3": pct_z_out,
                "Dropout_Rate_Outlier_Pct": dr_out,
                "Dropout_Rate_NonOutlier_Pct": dr_in,
            }
        )

    desc_df = pd.DataFrame(desc_rows)
    outlier_df = pd.DataFrame(outlier_rows).sort_values("Persen_Outlier_IQR", ascending=False)
    desc_df.to_csv(OUTPUT_DIR / "stage04_descriptive_stats.csv", index=False, encoding="utf-8-sig")
    outlier_df.to_csv(OUTPUT_DIR / "stage04_outlier_summary.csv", index=False, encoding="utf-8-sig")

    # 2. Analisis Nilai Nol Bersyarat (Implicit / Structural Zero)
    s1_grade_zero = df["Curricular units 1st sem (grade)"] == 0
    s2_grade_zero = df["Curricular units 2nd sem (grade)"] == 0
    s1_app_zero = df["Curricular units 1st sem (approved)"] == 0
    s2_app_zero = df["Curricular units 2nd sem (approved)"] == 0
    s1_enr_zero = df["Curricular units 1st sem (enrolled)"] == 0
    s2_enr_zero = df["Curricular units 2nd sem (enrolled)"] == 0

    conditional_zero_analysis = {
        "explicit_nan_total": int(df.isnull().sum().sum()),
        "sem1_grade_zero_count": int(s1_grade_zero.sum()),
        "sem1_grade_zero_pct": round(float(s1_grade_zero.mean() * 100), 2),
        "sem1_grade_zero_matches_approved_zero": bool((s1_grade_zero == s1_app_zero).all()),
        "sem1_grade_zero_dropout_rate_pct": round(float(df.loc[s1_grade_zero, "target_dropout"].mean() * 100), 2),
        "sem1_grade_nonzero_dropout_rate_pct": round(float(df.loc[~s1_grade_zero, "target_dropout"].mean() * 100), 2),
        "sem1_enrolled_zero_count": int(s1_enr_zero.sum()),
        "sem2_grade_zero_count": int(s2_grade_zero.sum()),
        "sem2_grade_zero_pct": round(float(s2_grade_zero.mean() * 100), 2),
        "sem2_grade_zero_matches_approved_zero": bool((s2_grade_zero == s2_app_zero).all()),
        "sem2_grade_zero_dropout_rate_pct": round(float(df.loc[s2_grade_zero, "target_dropout"].mean() * 100), 2),
        "sem2_grade_nonzero_dropout_rate_pct": round(float(df.loc[~s2_grade_zero, "target_dropout"].mean() * 100), 2),
        "sem2_enrolled_zero_count": int(s2_enr_zero.sum()),
        "sem1_grade_mean_nonzero": round(float(df.loc[~s1_grade_zero, "Curricular units 1st sem (grade)"].mean()), 3),
        "sem2_grade_mean_nonzero": round(float(df.loc[~s2_grade_zero, "Curricular units 2nd sem (grade)"].mean()), 3),
    }

    # 3. Analisis Korelasi (Pearson & Spearman) & Multikolinearitas
    corr_cols = NUMERIC_COLS + BINARY_COLS
    pearson_mat = df[corr_cols + ["target_dropout"]].corr(method="pearson")
    spearman_mat = df[corr_cols + ["target_dropout"]].corr(method="spearman")

    target_corr_rows = []
    for col in corr_cols:
        r_p = float(pearson_mat.loc[col, "target_dropout"])
        r_s = float(spearman_mat.loc[col, "target_dropout"])
        target_corr_rows.append(
            {
                "Fitur": col,
                "Pearson_r": round(r_p, 4),
                "Abs_Pearson_r": round(abs(r_p), 4),
                "Spearman_rho": round(r_s, 4),
                "Abs_Spearman_rho": round(abs(r_s), 4),
            }
        )
    target_corr_df = pd.DataFrame(target_corr_rows).sort_values("Abs_Spearman_rho", ascending=False)
    target_corr_df.to_csv(OUTPUT_DIR / "stage04_target_correlations.csv", index=False, encoding="utf-8-sig")

    # Pasangan multikolinearitas tinggi (|Pearson r| >= 0.70 antar-fitur)
    high_corr_pairs = []
    for i in range(len(corr_cols)):
        for j in range(i + 1, len(corr_cols)):
            c1, c2 = corr_cols[i], corr_cols[j]
            rp = float(pearson_mat.loc[c1, c2])
            rs = float(spearman_mat.loc[c1, c2])
            if abs(rp) >= 0.70:
                high_corr_pairs.append(
                    {
                        "Fitur_1": c1,
                        "Fitur_2": c2,
                        "Pearson_r": round(rp, 4),
                        "Spearman_rho": round(rs, 4),
                    }
                )
    high_corr_pairs.sort(key=lambda x: abs(x["Pearson_r"]), reverse=True)

    # 4. Analisis Tingkat Dropout Lintas Fitur Biner & Domain Kunci
    binary_dropout_summary = {}
    for col in BINARY_COLS:
        grp = df.groupby(col)["target_dropout"].agg(["count", "sum", "mean"])
        binary_dropout_summary[col] = {
            str(int(k)): {
                "n": int(row["count"]),
                "dropout_n": int(row["sum"]),
                "dropout_rate_pct": round(float(row["mean"] * 100), 2),
            }
            for k, row in grp.iterrows()
        }

    # Analisis sub-kelompok 3 kelas asli (Graduate vs Enrolled vs Dropout)
    three_class_profile = {}
    key_profile_cols = [
        "Age at enrollment",
        "Admission grade",
        "Tuition fees up to date",
        "Debtor",
        "Scholarship holder",
        "Curricular units 1st sem (approved)",
        "Curricular units 1st sem (grade)",
        "Curricular units 2nd sem (approved)",
        "Curricular units 2nd sem (grade)",
    ]
    for cls in ["Graduate", "Enrolled", "Dropout"]:
        sub = df[df["Target"] == cls]
        three_class_profile[cls] = {
            "n": int(len(sub)),
            "mean": {c: round(float(sub[c].mean()), 3) for c in key_profile_cols},
            "median": {c: round(float(sub[c].median()), 3) for c in key_profile_cols},
        }

    # Tingkat dropout per kelompok usia & application order & top/bottom Course
    age_bins = pd.cut(df["Age at enrollment"], bins=[16, 19, 22, 29, 70], labels=["17–19 th", "20–22 th", "23–29 th", "≥30 th"])
    age_grp = df.groupby(age_bins, observed=False)["target_dropout"].agg(["count", "mean"])
    age_dropout = {
        str(k): {"n": int(r["count"]), "dropout_rate_pct": round(float(r["mean"] * 100), 2)}
        for k, r in age_grp.iterrows()
    }

    course_grp = df.groupby("Course")["target_dropout"].agg(["count", "mean"]).sort_values("mean", ascending=False)
    course_dropout_top_bottom = {
        "highest_3": [
            {"course_code": int(idx), "n": int(r["count"]), "dropout_rate_pct": round(float(r["mean"] * 100), 2)}
            for idx, r in course_grp.head(3).iterrows()
        ],
        "lowest_3": [
            {"course_code": int(idx), "n": int(r["count"]), "dropout_rate_pct": round(float(r["mean"] * 100), 2)}
            for idx, r in course_grp.tail(3).iterrows()
        ],
    }

    # Audit frekuensi kategori langka (n < 20) pada 9 fitur nominal
    rare_cat_summary = {}
    for col in NOMINAL_COLS:
        vc = df[col].value_counts()
        rare_cnt = int((vc < 20).sum())
        rare_rows = int(vc[vc < 20].sum())
        rare_cat_summary[col] = {
            "n_unique": int(len(vc)),
            "n_categories_lt20": rare_cnt,
            "rows_in_rare_lt20": rare_rows,
            "pct_rows_rare_lt20": round(rare_rows / n_rows * 100, 2),
        }

    # ==================== VISUALISASI ILMIAH (4 GAMBAR) ====================
    sns.set_theme(style="whitegrid", font_scale=0.95)

    # GAMBAR 1: Distribusi 6 Fitur Numerik Utama (Dropout vs Non-Dropout)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2), dpi=180)
    plot_specs = [
        ("Age at enrollment", "Usia saat Mendaftar (Tahun)"),
        ("Admission grade", "Nilai Seleksi Masuk (0–200)"),
        ("Curricular units 1st sem (approved)", "Mata Kuliah Lulus Sem. 1"),
        ("Curricular units 1st sem (grade)", "Rata-rata Nilai Sem. 1 (0–20)"),
        ("Curricular units 2nd sem (approved)", "Mata Kuliah Lulus Sem. 2"),
        ("Curricular units 2nd sem (grade)", "Rata-rata Nilai Sem. 2 (0–20)"),
    ]
    df["Status_Biner"] = df["target_dropout"].map({0: "Non-Dropout (0)", 1: "Dropout (1)"})
    palette_bin = {"Non-Dropout (0)": "#1565C0", "Dropout (1)": "#C62828"}

    for ax, (col, xlabel) in zip(axes.flat, plot_specs):
        sns.histplot(
            data=df,
            x=col,
            hue="Status_Biner",
            palette=palette_bin,
            stat="density",
            common_norm=False,
            bins=25,
            alpha=0.45,
            kde=True,
            ax=ax,
            legend=(ax is axes[0, 0]),
        )
        med0 = df.loc[df["target_dropout"] == 0, col].median()
        med1 = df.loc[df["target_dropout"] == 1, col].median()
        ax.axvline(med0, color="#0D47A1", linestyle="--", linewidth=1.4)
        ax.axvline(med1, color="#8E0000", linestyle=":", linewidth=1.6)
        ax.set_title(xlabel, fontweight="bold", pad=6)
        ax.set_xlabel("")
        ax.set_ylabel("Densitas")
        ax.text(
            0.97,
            0.93,
            f"Med Non-DO: {med0:.1f}\nMed DO: {med1:.1f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85, edgecolor="#CCCCCC"),
        )
    if axes[0, 0].get_legend() is not None:
        axes[0, 0].get_legend().set_title("Status")
    fig.suptitle(
        "Perbandingan Distribusi 6 Fitur Numerik Utama: Dropout vs Non-Dropout (N = 4.424)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig1_path = FIG_DIR / "fig04_1_distribusi_fitur_utama.png"
    fig.savefig(fig1_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # GAMBAR 2: Analisis Outlier Metode IQR (Persentase Outlier + Perbandingan Rate Dropout)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=180, gridspec_kw={"width_ratios": [1.35, 1.0]})
    top_out = outlier_df[outlier_df["Total_Outlier_IQR"] > 0].copy()
    short_names = {
        "Curricular units 1st sem (grade)": "Nilai Sem. 1",
        "Curricular units 2nd sem (grade)": "Nilai Sem. 2",
        "Curricular units 1st sem (credited)": "MK Diakui Sem. 1",
        "Curricular units 2nd sem (credited)": "MK Diakui Sem. 2",
        "Curricular units 1st sem (enrolled)": "MK Diambil Sem. 1",
        "Curricular units 2nd sem (enrolled)": "MK Diambil Sem. 2",
        "Curricular units 1st sem (evaluations)": "Evaluasi Sem. 1",
        "Curricular units 2nd sem (evaluations)": "Evaluasi Sem. 2",
        "Curricular units 1st sem (approved)": "MK Lulus Sem. 1",
        "Curricular units 2nd sem (approved)": "MK Lulus Sem. 2",
        "Curricular units 1st sem (without evaluations)": "Tanpa Evaluasi Sem. 1",
        "Curricular units 2nd sem (without evaluations)": "Tanpa Evaluasi Sem. 2",
        "Age at enrollment": "Usia saat Mendaftar",
        "Application order": "Urutan Pilihan Prodi",
        "Previous qualification (grade)": "Nilai Kualifikasi Sblm.",
        "Admission grade": "Nilai Seleksi Masuk",
    }
    top_out["Label"] = top_out["Fitur"].map(lambda x: short_names.get(x, x))
    y_pos = np.arange(len(top_out))
    bars = axes[0].barh(y_pos, top_out["Persen_Outlier_IQR"], color="#E65100", alpha=0.85, edgecolor="#333333", linewidth=0.6)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(top_out["Label"], fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Persentase Observasi di Luar Batas 1,5 × IQR (%)")
    axes[0].set_title("Proporsi Outlier (Metode IQR) pada Fitur Numerik", fontweight="bold", pad=8)
    axes[0].set_xlim(0, top_out["Persen_Outlier_IQR"].max() * 1.22)
    for bar, pct, cnt in zip(bars, top_out["Persen_Outlier_IQR"], top_out["Total_Outlier_IQR"]):
        axes[0].text(
            pct + 0.35,
            bar.get_y() + bar.get_height() / 2,
            f"{pct:.2f}% ({cnt})",
            va="center",
            fontsize=8.3,
        )

    # Panel kanan: Tingkat dropout outlier vs non-outlier untuk 6 fitur teratas ber-outlier signifikan
    focus_out_cols = [
        "Curricular units 2nd sem (grade)",
        "Curricular units 1st sem (grade)",
        "Age at enrollment",
        "Curricular units 1st sem (without evaluations)",
        "Curricular units 1st sem (credited)",
        "Admission grade",
    ]
    sub_out = outlier_df[outlier_df["Fitur"].isin(focus_out_cols)].copy()
    sub_out["Label"] = sub_out["Fitur"].map(lambda x: short_names.get(x, x))
    x_idx = np.arange(len(sub_out))
    w = 0.40
    b1 = axes[1].bar(x_idx - w / 2, sub_out["Dropout_Rate_Outlier_Pct"], width=w * 0.92, label="Kelompok Outlier IQR", color="#C62828")
    b2 = axes[1].bar(x_idx + w / 2, sub_out["Dropout_Rate_NonOutlier_Pct"], width=w * 0.92, label="Kelompok Non-Outlier", color="#1565C0")
    axes[1].set_xticks(x_idx)
    axes[1].set_xticklabels(sub_out["Label"], rotation=28, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Tingkat Putus Studi / Dropout (%)")
    axes[1].set_ylim(0, 108)
    axes[1].set_title("Tingkat Dropout: Outlier vs Non-Outlier", fontweight="bold", pad=8)
    axes[1].legend(frameon=True, fontsize=8.5)
    for bar in b1:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2 - 0.03, h + 1.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.0, color="#8E0000", fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2 + 0.03, h + 1.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.0, color="#0D47A1", fontweight="bold")

    fig.suptitle(
        "Analisis Outlier IQR dan Bukti Sinyal Informatifnya terhadap Risiko Putus Studi",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig2_path = FIG_DIR / "fig04_2_analisis_outlier_iqr.png"
    fig.savefig(fig2_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # GAMBAR 3: Korelasi Fitur dengan Target & Heatmap Multikolinearitas
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=180, gridspec_kw={"width_ratios": [1.0, 1.35]})
    top14 = target_corr_df.head(14).copy()
    rename_short = {
        **short_names,
        "Tuition fees up to date": "SPP Lancar (0/1)",
        "Debtor": "Status Penunggak (0/1)",
        "Scholarship holder": "Penerima Beasiswa (0/1)",
        "Gender": "Gender Laki-laki (0/1)",
        "Displaced": "Perantau (0/1)",
        "Daytime/evening attendance": "Kelas Pagi/Siang (0/1)",
        "Unemployment rate": "Pengangguran (%)",
        "Inflation rate": "Inflasi (%)",
        "GDP": "GDP",
    }
    top14["Label"] = top14["Fitur"].map(lambda x: rename_short.get(x, x))
    colors_corr = ["#C62828" if v > 0 else "#1565C0" for v in top14["Spearman_rho"]]
    y_c = np.arange(len(top14))
    axes[0].barh(y_c, top14["Spearman_rho"], color=colors_corr, alpha=0.88, edgecolor="#333333", linewidth=0.5)
    axes[0].axvline(0, color="#222222", linewidth=0.9)
    axes[0].set_yticks(y_c)
    axes[0].set_yticklabels(top14["Label"], fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlim(-0.72, 0.45)
    axes[0].set_xlabel("Koefisien Korelasi Spearman (ρ) terhadap Target Dropout")
    axes[0].set_title("14 Fitur dengan Korelasi Terkuat terhadap Dropout", fontweight="bold", pad=8)
    for idx_v, val in enumerate(top14["Spearman_rho"]):
        offset = 0.015 if val >= 0 else -0.015
        ha = "left" if val >= 0 else "right"
        axes[0].text(val + offset, idx_v, f"{val:+.3f}", va="center", ha=ha, fontsize=8.3, fontweight="bold")

    # Heatmap korelasi Pearson untuk 12 fitur numerik/biner utama (menyoroti multikolinearitas)
    heat_cols = [
        "Tuition fees up to date",
        "Debtor",
        "Scholarship holder",
        "Age at enrollment",
        "Admission grade",
        "Previous qualification (grade)",
        "Curricular units 1st sem (enrolled)",
        "Curricular units 1st sem (approved)",
        "Curricular units 1st sem (grade)",
        "Curricular units 2nd sem (enrolled)",
        "Curricular units 2nd sem (approved)",
        "Curricular units 2nd sem (grade)",
    ]
    heat_labels = [rename_short.get(c, c) for c in heat_cols]
    hm = df[heat_cols].corr(method="pearson")
    hm.index = heat_labels
    hm.columns = heat_labels
    mask = np.triu(np.ones_like(hm, dtype=bool), k=1)
    sns.heatmap(
        hm,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        annot_kws={"size": 7.6},
        cbar_kws={"shrink": 0.82, "label": "Korelasi Pearson (r)"},
        ax=axes[1],
    )
    axes[1].set_title("Matriks Korelasi Pearson & Deteksi Multikolinearitas", fontweight="bold", pad=8)
    axes[1].tick_params(axis="x", rotation=40, labelsize=8.3)
    axes[1].tick_params(axis="y", rotation=0, labelsize=8.3)

    fig.suptitle(
        "Analisis Korelasi terhadap Target Putus Studi dan Struktur Multikolinearitas Fitur",
        fontsize=12.2,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig3_path = FIG_DIR / "fig04_3_korelasi_dan_multikolinearitas.png"
    fig.savefig(fig3_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # GAMBAR 4: Analisis Domain — Tingkat Dropout Lintas Faktor Finansial/Demografi & Profil 3 Kelas Asli
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=180, gridspec_kw={"width_ratios": [1.25, 1.0]})

    domain_items = [
        ("SPP Tidak Lancar (0)", df.loc[df["Tuition fees up to date"] == 0, "target_dropout"].mean() * 100),
        ("SPP Lancar (1)", df.loc[df["Tuition fees up to date"] == 1, "target_dropout"].mean() * 100),
        ("Status Penunggak (1)", df.loc[df["Debtor"] == 1, "target_dropout"].mean() * 100),
        ("Bukan Penunggak (0)", df.loc[df["Debtor"] == 0, "target_dropout"].mean() * 100),
        ("Bukan Beasiswa (0)", df.loc[df["Scholarship holder"] == 0, "target_dropout"].mean() * 100),
        ("Penerima Beasiswa (1)", df.loc[df["Scholarship holder"] == 1, "target_dropout"].mean() * 100),
        ("Laki-laki (1)", df.loc[df["Gender"] == 1, "target_dropout"].mean() * 100),
        ("Perempuan (0)", df.loc[df["Gender"] == 0, "target_dropout"].mean() * 100),
        ("Usia ≥30 Tahun", df.loc[df["Age at enrollment"] >= 30, "target_dropout"].mean() * 100),
        ("Usia 17–19 Tahun", df.loc[df["Age at enrollment"] <= 19, "target_dropout"].mean() * 100),
        ("Nilai Sem. 1 = 0", df.loc[df["Curricular units 1st sem (grade)"] == 0, "target_dropout"].mean() * 100),
        ("Nilai Sem. 1 > 0", df.loc[df["Curricular units 1st sem (grade)"] > 0, "target_dropout"].mean() * 100),
    ]
    d_labels = [x[0] for x in domain_items]
    d_vals = [x[1] for x in domain_items]
    d_colors = ["#C62828" if v > 32.12 else "#2E7D32" for v in d_vals]
    y_d = np.arange(len(d_labels))
    axes[0].barh(y_d, d_vals, color=d_colors, alpha=0.86, edgecolor="#333333", linewidth=0.5)
    axes[0].axvline(32.12, color="#222222", linestyle="--", linewidth=1.2, label="Rata-rata Keseluruhan (32,12%)")
    axes[0].set_yticks(y_d)
    axes[0].set_yticklabels(d_labels, fontsize=8.8)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 102)
    axes[0].set_xlabel("Tingkat Putus Studi / Dropout (%)")
    axes[0].set_title("Tingkat Dropout Berdasarkan Sub-Kelompok Domain Kunci", fontweight="bold", pad=8)
    axes[0].legend(loc="lower right", fontsize=8.5, frameon=True)
    for i_d, v_d in enumerate(d_vals):
        axes[0].text(v_d + 1.2, i_d, f"{v_d:.1f}%", va="center", fontsize=8.2, fontweight="bold")

    # Panel kanan: Posisi sub-kelompok Enrolled antara Graduate dan Dropout (rata-rata MK lulus & nilai)
    cls_order = ["Graduate", "Enrolled", "Dropout"]
    x_cls = np.arange(len(cls_order))
    m_app1 = [three_class_profile[c]["mean"]["Curricular units 1st sem (approved)"] for c in cls_order]
    m_app2 = [three_class_profile[c]["mean"]["Curricular units 2nd sem (approved)"] for c in cls_order]
    m_grd1 = [three_class_profile[c]["mean"]["Curricular units 1st sem (grade)"] for c in cls_order]
    m_grd2 = [three_class_profile[c]["mean"]["Curricular units 2nd sem (grade)"] for c in cls_order]

    w2 = 0.2
    axes[1].bar(x_cls - 1.5 * w2, m_app1, width=w2, label="Rata-rata MK Lulus Sem. 1", color="#1E88E5")
    axes[1].bar(x_cls - 0.5 * w2, m_app2, width=w2, label="Rata-rata MK Lulus Sem. 2", color="#0D47A1")
    axes[1].bar(x_cls + 0.5 * w2, m_grd1, width=w2, label="Rata-rata Nilai Sem. 1", color="#FB8C00")
    axes[1].bar(x_cls + 1.5 * w2, m_grd2, width=w2, label="Rata-rata Nilai Sem. 2", color="#E65100")
    axes[1].set_xticks(x_cls)
    axes[1].set_xticklabels(["Graduate\n(n=2.209)", "Enrolled\n(n=794)", "Dropout\n(n=1.421)"], fontsize=9)
    axes[1].set_ylabel("Nilai Rata-rata (Unit / Skala 0–20)")
    axes[1].set_ylim(0, 15.8)
    axes[1].set_title("Profil Akademik 3 Kelas Asli (Posisi Transisi 'Enrolled')", fontweight="bold", pad=8)
    axes[1].legend(fontsize=8, frameon=True, loc="upper right")
    for p in axes[1].patches:
        h = p.get_height()
        axes[1].text(p.get_x() + p.get_width() / 2, h + 0.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.4)

    fig.suptitle(
        "Analisis Risiko Putus Studi Berbasis Domain dan Profil Sub-Kelompok Target Asli",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig4_path = FIG_DIR / "fig04_4_tingkat_dropout_domain.png"
    fig.savefig(fig4_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Simpan ringkasan lengkap JSON
    eda_summary = {
        "n_rows": n_rows,
        "conditional_zero_analysis": conditional_zero_analysis,
        "top_10_outlier_features": outlier_df.head(10).to_dict(orient="records"),
        "top_12_target_correlations": target_corr_df.head(12).to_dict(orient="records"),
        "high_multicollinearity_pairs_abs_r_ge_070": high_corr_pairs,
        "binary_dropout_rates": binary_dropout_summary,
        "age_group_dropout_rates": age_dropout,
        "course_dropout_extremes": course_dropout_top_bottom,
        "three_class_profile": three_class_profile,
        "rare_nominal_categories_lt20": rare_cat_summary,
        "figures": [str(fig1_path), str(fig2_path), str(fig3_path), str(fig4_path)],
    }

    summary_path = OUTPUT_DIR / "stage04_eda_summary.json"
    summary_path.write_text(json.dumps(eda_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== RINGKASAN EKSEKUSI TAHAP 4: EDA ===")
    print("1. Nol bersyarat (Conditional Zero):", json.dumps(conditional_zero_analysis, indent=2))
    print("\n2. Top 6 Fitur Outlier IQR:")
    print(outlier_df[["Fitur", "Total_Outlier_IQR", "Persen_Outlier_IQR", "Dropout_Rate_Outlier_Pct", "Dropout_Rate_NonOutlier_Pct"]].head(6).to_string(index=False))
    print("\n3. Top 10 Korelasi terhadap Target Dropout (Spearman & Pearson):")
    print(target_corr_df.head(10).to_string(index=False))
    print(f"\n4. Jumlah pasangan multikolinearitas tinggi (|Pearson r| >= 0.70): {len(high_corr_pairs)}")
    for pair in high_corr_pairs[:10]:
        print(f"   - {pair['Fitur_1']} <-> {pair['Fitur_2']}: r={pair['Pearson_r']}, rho={pair['Spearman_rho']}")
    print("\n5. Ringkasan 4 gambar berhasil disimpan di outputs/figures/.")


if __name__ == "__main__":
    main()
