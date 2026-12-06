"""
Tahap 3 — Akuisisi Dataset dan Pemahaman Data (Data Understanding)
Proyek TAS BD003 – Machine Learning / RPS MR-446 (S2 Sains Data, FSM UKSW)

Skrip ini membaca data mentah UCI ID 697 (Predict Students' Dropout and Academic Success)
tanpa memodifikasi berkas asli di data/raw/, memeriksa dimensi, tipe variabel aktual & semantik,
kualitas dasar (duplikat, nilai hilang, anomali nama kolom), distribusi target (3 kelas asli
dan biner), serta menghasilkan Data Dictionary lengkap dan visualisasi distribusi kelas.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ZIP_PATH = PROJECT_ROOT / "data" / "raw" / "uci_697_raw.zip"
RAW_CSV_PATH = PROJECT_ROOT / "data" / "raw" / "data.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"


# Metadata domain resmi berdasarkan Realinho et al. (2022), Data 7(11), 146 & UCI ID 697
VARIABLE_METADATA = {
    "Marital status": (
        "Blok A: Demografi & Sosial-Ekonomi",
        "Kategorikal Nominal (kode integer)",
        "Status pernikahan mahasiswa saat mendaftar (1=Lajang, 2=Menikah, 3=Duda/Janda, 4=Bercerai, 5=Serikat fakta, 6=Berpisah resmi).",
    ),
    "Application mode": (
        "Blok B: Jalur & Kualifikasi Awal",
        "Kategorikal Nominal (kode integer)",
        "Metode/jalur pendaftaran masuk perguruan tinggi (kode numerik kategori resmi sistem penerimaan Portugal).",
    ),
    "Application order": (
        "Blok B: Jalur & Kualifikasi Awal",
        "Numerik Diskrit / Ordinal",
        "Urutan preferensi pilihan program studi oleh calon mahasiswa (0=pilihan pertama hingga 9=pilihan terakhir).",
    ),
    "Course": (
        "Blok B: Jalur & Kualifikasi Awal",
        "Kategorikal Nominal (kode integer)",
        "Kode program studi yang diambil mahasiswa (17 program studi di Polytechnic Institute of Portalegre).",
    ),
    "Daytime/evening attendance": (
        "Blok B: Jalur & Kualifikasi Awal",
        "Kategorikal Biner (0/1)",
        "Jadwal perkuliahan (1=Kelas pagi/siang [daytime], 0=Kelas malam [evening]).",
    ),
    "Previous qualification": (
        "Blok B: Jalur & Kualifikasi Awal",
        "Kategorikal Nominal (kode integer)",
        "Jenis kualifikasi pendidikan sebelum mendaftar di perguruan tinggi.",
    ),
    "Previous qualification (grade)": (
        "Blok B: Jalur & Kualifikasi Awal",
        "Numerik Kontinu",
        "Nilai kualifikasi pendidikan sebelumnya (skala 0–200 pada sistem pendidikan Portugal).",
    ),
    "Nacionality": (
        "Blok A: Demografi & Sosial-Ekonomi",
        "Kategorikal Nominal (kode integer)",
        "Kewarganegaraan mahasiswa (ejaan asli pada CSV UCI: 'Nacionality'; 1=Portugal, kode lain=negara lain).",
    ),
    "Mother's qualification": (
        "Blok A: Demografi & Sosial-Ekonomi",
        "Kategorikal Nominal (kode integer)",
        "Tingkat pendidikan terakhir ibu mahasiswa (kode kategori resmi).",
    ),
    "Father's qualification": (
        "Blok A: Demografi & Sosial-Ekonomi",
        "Kategorikal Nominal (kode integer)",
        "Tingkat pendidikan terakhir ayah mahasiswa (kode kategori resmi).",
    ),
    "Mother's occupation": (
        "Blok A: Demografi & Sosial-Ekonomi",
        "Kategorikal Nominal (kode integer)",
        "Kategori pekerjaan ibu mahasiswa (kode klasifikasi profesi).",
    ),
    "Father's occupation": (
        "Blok A: Demografi & Sosial-Ekonomi",
        "Kategorikal Nominal (kode integer)",
        "Kategori pekerjaan ayah mahasiswa (kode klasifikasi profesi).",
    ),
    "Admission grade": (
        "Blok B: Jalur & Kualifikasi Awal",
        "Numerik Kontinu",
        "Nilai seleksi masuk perguruan tinggi (skala 0–200).",
    ),
    "Displaced": (
        "Blok A: Demografi & Sosial-Ekonomi",
        "Kategorikal Biner (0/1)",
        "Status perantau/pindah domisili untuk kuliah (1=Ya, 0=Tidak).",
    ),
    "Educational special needs": (
        "Blok A: Demografi & Sosial-Ekonomi",
        "Kategorikal Biner (0/1)",
        "Status kebutuhan pendidikan khusus (1=Ya, 0=Tidak).",
    ),
    "Debtor": (
        "Blok A: Demografi & Sosial-Ekonomi",
        "Kategorikal Biner (0/1)",
        "Status penunggak kewajiban keuangan pada institusi (1=Ya/Menunggak, 0=Tidak).",
    ),
    "Tuition fees up to date": (
        "Blok A: Demografi & Sosial-Ekonomi",
        "Kategorikal Biner (0/1)",
        "Status ketepatan pembayaran biaya kuliah/SPP (1=Lancar/Tepat waktu, 0=Tidak lancar).",
    ),
    "Gender": (
        "Blok A: Demografi & Sosial-Ekonomi",
        "Kategorikal Biner (0/1)",
        "Jenis kelamin mahasiswa (1=Laki-laki, 0=Perempuan).",
    ),
    "Scholarship holder": (
        "Blok A: Demografi & Sosial-Ekonomi",
        "Kategorikal Biner (0/1)",
        "Status penerima beasiswa (1=Penerima beasiswa, 0=Bukan penerima).",
    ),
    "Age at enrollment": (
        "Blok A: Demografi & Sosial-Ekonomi",
        "Numerik Diskrit",
        "Usia mahasiswa saat mendaftar pertama kali (tahun).",
    ),
    "International": (
        "Blok A: Demografi & Sosial-Ekonomi",
        "Kategorikal Biner (0/1)",
        "Status mahasiswa internasional (1=Internasional, 0=Domestik).",
    ),
    "Curricular units 1st sem (credited)": (
        "Blok C: Performa Semester 1",
        "Numerik Diskrit",
        "Jumlah mata kuliah/unit kurikuler yang diakui (credited) pada semester 1.",
    ),
    "Curricular units 1st sem (enrolled)": (
        "Blok C: Performa Semester 1",
        "Numerik Diskrit",
        "Jumlah mata kuliah yang diambil (enrolled) pada semester 1.",
    ),
    "Curricular units 1st sem (evaluations)": (
        "Blok C: Performa Semester 1",
        "Numerik Diskrit",
        "Jumlah evaluasi/ujian mata kuliah yang diikuti pada semester 1.",
    ),
    "Curricular units 1st sem (approved)": (
        "Blok C: Performa Semester 1",
        "Numerik Diskrit",
        "Jumlah mata kuliah yang dinyatakan lulus (approved) pada semester 1.",
    ),
    "Curricular units 1st sem (grade)": (
        "Blok C: Performa Semester 1",
        "Numerik Kontinu",
        "Rata-rata nilai mata kuliah pada semester 1 (skala 0–20; 0 jika tidak ada yang lulus).",
    ),
    "Curricular units 1st sem (without evaluations)": (
        "Blok C: Performa Semester 1",
        "Numerik Diskrit",
        "Jumlah mata kuliah yang diambil tanpa mengikuti evaluasi pada semester 1.",
    ),
    "Curricular units 2nd sem (credited)": (
        "Blok D: Performa Semester 2",
        "Numerik Diskrit",
        "Jumlah mata kuliah/unit kurikuler yang diakui (credited) pada semester 2.",
    ),
    "Curricular units 2nd sem (enrolled)": (
        "Blok D: Performa Semester 2",
        "Numerik Diskrit",
        "Jumlah mata kuliah yang diambil (enrolled) pada semester 2.",
    ),
    "Curricular units 2nd sem (evaluations)": (
        "Blok D: Performa Semester 2",
        "Numerik Diskrit",
        "Jumlah evaluasi/ujian mata kuliah yang diikuti pada semester 2.",
    ),
    "Curricular units 2nd sem (approved)": (
        "Blok D: Performa Semester 2",
        "Numerik Diskrit",
        "Jumlah mata kuliah yang dinyatakan lulus (approved) pada semester 2.",
    ),
    "Curricular units 2nd sem (grade)": (
        "Blok D: Performa Semester 2",
        "Numerik Kontinu",
        "Rata-rata nilai mata kuliah pada semester 2 (skala 0–20; 0 jika tidak ada yang lulus).",
    ),
    "Curricular units 2nd sem (without evaluations)": (
        "Blok D: Performa Semester 2",
        "Numerik Diskrit",
        "Jumlah mata kuliah yang diambil tanpa mengikuti evaluasi pada semester 2.",
    ),
    "Unemployment rate": (
        "Blok E: Makroekonomi",
        "Numerik Kontinu",
        "Tingkat pengangguran makroekonomi (%) pada periode kohort masuk.",
    ),
    "Inflation rate": (
        "Blok E: Makroekonomi",
        "Numerik Kontinu",
        "Laju inflasi makroekonomi (%) pada periode kohort masuk.",
    ),
    "GDP": (
        "Blok E: Makroekonomi",
        "Numerik Kontinu",
        "Indikator pertumbuhan Produk Domestik Bruto (GDP) pada periode kohort masuk.",
    ),
    "Target": (
        "Variabel Target",
        "Kategorikal Target (3 kelas asli)",
        "Status akademik pada akhir masa studi normal: Dropout, Enrolled, atau Graduate.",
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Cek BOM pada awal berkas mentah
    with RAW_CSV_PATH.open("rb") as f:
        first_bytes = f.read(4)
    has_utf8_bom = first_bytes.startswith(b"\xef\xbb\xbf")

    # Baca CSV mentah dengan delimiter ';' tanpa memodifikasi berkas asli
    df_raw = pd.read_csv(RAW_CSV_PATH, sep=";", encoding="utf-8-sig")

    raw_columns = list(df_raw.columns)
    anomalous_columns = [
        {"raw_repr": repr(c), "stripped": c.strip()}
        for c in raw_columns
        if c != c.strip() or c == "Nacionality"
    ]

    # Salinan kerja dengan pembersihan whitespace nama kolom (hanya di memori)
    df = df_raw.copy()
    df.columns = [c.strip() for c in df.columns]

    n_rows, n_cols = df.shape
    n_features = n_cols - 1
    n_duplicates = int(df.duplicated().sum())
    total_missing = int(df.isnull().sum().sum())
    memory_mb = float(df.memory_usage(deep=True).sum() / (1024 ** 2))

    # Bangun Data Dictionary lengkap
    dict_rows = []
    for idx, (raw_col, clean_col) in enumerate(zip(raw_columns, df.columns), start=1):
        s = df[clean_col]
        block, sem_type, desc = VARIABLE_METADATA.get(
            clean_col, ("Lainnya", "Perlu verifikasi", "-")
        )
        is_num = pd.api.types.is_numeric_dtype(s)
        min_val = round(float(s.min()), 4) if is_num else "-"
        max_val = round(float(s.max()), 4) if is_num else "-"
        sample_vals = ", ".join(str(v) for v in s.dropna().unique()[:5])
        dict_rows.append(
            {
                "No": idx,
                "Nama_Kolom_Asli": repr(raw_col),
                "Nama_Kolom_Bersih": clean_col,
                "Blok_Fitur": block,
                "Tipe_Pandas": str(s.dtype),
                "Tipe_Semantik": sem_type,
                "Jumlah_Missing": int(s.isnull().sum()),
                "Persen_Missing": round(float(s.isnull().mean() * 100), 4),
                "Jumlah_Unik": int(s.nunique(dropna=True)),
                "Nilai_Min": min_val,
                "Nilai_Maks": max_val,
                "Contoh_Nilai": sample_vals,
                "Deskripsi": desc,
            }
        )

    data_dict_df = pd.DataFrame(dict_rows)
    dict_csv_path = PROCESSED_DIR / "data_dictionary.csv"
    data_dict_df.to_csv(dict_csv_path, index=False, encoding="utf-8-sig")

    # Ringkasan tipe semantik & pandas
    pandas_dtype_counts = {str(k): int(v) for k, v in df.dtypes.value_counts().items()}
    semantic_type_counts = {
        str(k): int(v) for k, v in data_dict_df["Tipe_Semantik"].value_counts().items()
    }
    block_counts = {
        str(k): int(v) for k, v in data_dict_df["Blok_Fitur"].value_counts().items()
    }

    # Distribusi target asli (3 kelas) dan biner (Dropout vs Non-Dropout)
    target_3class_counts = {
        str(k): int(v) for k, v in df["Target"].value_counts().items()
    }
    target_3class_pct = {
        str(k): round(float(v / n_rows * 100), 2)
        for k, v in target_3class_counts.items()
    }

    y_binary = (df["Target"] == "Dropout").astype(int)
    n_dropout = int((y_binary == 1).sum())
    n_non_dropout = int((y_binary == 0).sum())
    imbalance_ratio = round(float(n_non_dropout / n_dropout), 4)

    target_binary_summary = {
        "Non-Dropout (0: Graduate + Enrolled)": {
            "count": n_non_dropout,
            "pct": round(float(n_non_dropout / n_rows * 100), 2),
        },
        "Dropout (1: Berisiko)": {
            "count": n_dropout,
            "pct": round(float(n_dropout / n_rows * 100), 2),
        },
        "imbalance_ratio_neg_to_pos": imbalance_ratio,
    }

    # Visualisasi distribusi kelas asli vs biner (Bahasa Indonesia)
    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=180)

    # Panel A: 3 kelas asli
    order_3 = ["Graduate", "Dropout", "Enrolled"]
    counts_3 = [target_3class_counts[c] for c in order_3]
    pcts_3 = [target_3class_pct[c] for c in order_3]
    colors_3 = ["#2E7D32", "#C62828", "#EF6C00"]
    bars1 = axes[0].bar(order_3, counts_3, color=colors_3, width=0.58, edgecolor="#222222", linewidth=0.7)
    axes[0].set_title("Distribusi Kelas Asli Variabel Target (3 Kelas)", fontweight="bold", pad=10)
    axes[0].set_xlabel("Kategori Target Asli")
    axes[0].set_ylabel("Jumlah Mahasiswa")
    axes[0].set_ylim(0, max(counts_3) * 1.18)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, cnt, pct in zip(bars1, counts_3, pcts_3):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            cnt + 45,
            f"{cnt:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    # Panel B: Formulasi biner penelitian
    labels_2 = ["Non-Dropout (0)\n[Graduate + Enrolled]", "Dropout (1)\n[Berisiko Putus Studi]"]
    counts_2 = [n_non_dropout, n_dropout]
    pcts_2 = [
        target_binary_summary["Non-Dropout (0: Graduate + Enrolled)"]["pct"],
        target_binary_summary["Dropout (1: Berisiko)"]["pct"],
    ]
    colors_2 = ["#1565C0", "#C62828"]
    bars2 = axes[1].bar(labels_2, counts_2, color=colors_2, width=0.52, edgecolor="#222222", linewidth=0.7)
    axes[1].set_title(
        f"Distribusi Target Biner Penelitian (Rasio {imbalance_ratio:.2f} : 1)",
        fontweight="bold",
        pad=10,
    )
    axes[1].set_xlabel("Formulasi Target Klasifikasi Biner")
    axes[1].set_ylabel("Jumlah Mahasiswa")
    axes[1].set_ylim(0, max(counts_2) * 1.18)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, cnt, pct in zip(bars2, counts_2, pcts_2):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            cnt + 60,
            f"{cnt:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    fig.suptitle(
        "Distribusi Variabel Target Dataset UCI ID 697 (N = 4.424 Mahasiswa)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig_path = FIG_DIR / "fig03_target_distribution.png"
    fig.savefig(fig_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "raw_files": {
            "zip_path": str(RAW_ZIP_PATH),
            "zip_bytes": RAW_ZIP_PATH.stat().st_size,
            "zip_sha256": sha256_file(RAW_ZIP_PATH),
            "csv_path": str(RAW_CSV_PATH),
            "csv_bytes": RAW_CSV_PATH.stat().st_size,
            "csv_sha256": sha256_file(RAW_CSV_PATH),
            "delimiter": ";",
            "has_utf8_bom": has_utf8_bom,
        },
        "dimensions": {
            "n_rows": n_rows,
            "n_cols_total": n_cols,
            "n_predictor_features": n_features,
            "n_duplicates": n_duplicates,
            "total_missing_values": total_missing,
            "memory_usage_mb": round(memory_mb, 4),
        },
        "anomalous_column_names": anomalous_columns,
        "pandas_dtype_counts": pandas_dtype_counts,
        "semantic_type_counts": semantic_type_counts,
        "feature_block_counts": block_counts,
        "target_3class": {
            "counts": target_3class_counts,
            "pct": target_3class_pct,
        },
        "target_binary": target_binary_summary,
        "outputs": {
            "data_dictionary_csv": str(dict_csv_path),
            "target_distribution_fig": str(fig_path),
        },
    }

    summary_path = OUTPUT_DIR / "stage03_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== RINGKASAN TAHAP 3: PEMAHAMAN DATA (UCI ID 697) ===")
    print(f"Dimensi          : {n_rows} baris x {n_cols} kolom ({n_features} fitur + 1 target)")
    print(f"Duplikat baris   : {n_duplicates}")
    print(f"Total missing    : {total_missing}")
    print(f"Memori DataFrame : {memory_mb:.4f} MB")
    print(f"UTF-8 BOM        : {has_utf8_bom}")
    print(f"Anomali kolom    : {anomalous_columns}")
    print(f"Tipe Pandas      : {pandas_dtype_counts}")
    print(f"Tipe Semantik    : {semantic_type_counts}")
    print(f"Target 3 kelas   : {target_3class_counts} | %: {target_3class_pct}")
    print(f"Target Biner     : {target_binary_summary}")
    print(f"Data Dictionary  : {dict_csv_path}")
    print(f"Visualisasi      : {fig_path}")
    print(f"Summary JSON     : {summary_path}")


if __name__ == "__main__":
    main()
