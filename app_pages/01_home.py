"""Halaman 1 — Home: Ringkasan Eksekutif Proyek TAS DropoutML."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app_utils import load_json_output

st.caption(
    "Sistem Peringatan Dini Risiko Putus Studi dan Segmentasi Profil Akademik Mahasiswa "
    "Berbasis Explainable Machine Learning & Pendekatan Hibrida Klasterisasi–Klasifikasi"
)

s03 = load_json_output("stage03_summary.json")
s09 = load_json_output("stage09_summary.json")
s10 = load_json_output("stage10_summary.json")

gb_tune = next(r for r in s09["tuning_results"] if r["Model"] == "Gradient Boosting (Tuned)")
th_ew = next(r for r in s09["threshold_comparison"] if abs(r["Threshold"] - 0.24) < 1e-6)
gb_cal = s10["calibration_metrics"]["Gradient Boosting (Tuned)"]

# Hero Executive Banner
with st.container(border=True):
    st.subheader(":material/school: Ringkasan Eksekutif Penelitian")
    st.markdown(
        "Tingginya angka putus studi (*student dropout*) di pendidikan tinggi berdampak besar terhadap "
        "masa depan mahasiswa, efisiensi pendanaan institusi, serta akreditasi program studi. "
        "Dashboard **DropoutML UKSW** menyajikan kerangka pembelajaran mesin end-to-end yang "
        "**bebas kebocoran data (*zero data leakage*)**, **terkalibrasi secara probabilistik**, dan "
        "**dapat dijelaskan secara lokal melalui TreeSHAP** guna membantu **Dosen Wali** dan "
        "**Ketua Program Studi (Kaprodi)** melakukan intervensi akademik maupun finansial sejak dini."
    )

# 4 KPI Utama
col1, col2, col3, col4 = st.columns(4)
col1.metric(
    label="Total Mahasiswa (UCI ID 697)",
    value=f"{s03['dimensions']['n_rows']:,}".replace(",", "."),
    delta=f"32,12% Dropout ({s03['target_3class']['counts']['Dropout']:,} mhs)".replace(",", "."),
    delta_color="off",
    border=True,
)
col2.metric(
    label="Performa Uji (GB Tuned)",
    value=f"AUC {gb_tune['Test_ROCAUC_After']:.4f}",
    delta=f"Test F1 {gb_tune['Test_F1_After']:.4f} | Acc {gb_tune['Test_Acc_After'] * 100:.2f}%",
    border=True,
)
col3.metric(
    label="Recall Peringatan Dini (t = 0,24)",
    value=f"{th_ew['Test_Recall'] * 100:.2f}%",
    delta="FN turun 40,5% (42 → 25 kasus)",
    border=True,
)
col4.metric(
    label="Kalibrasi & Kecepatan Inferensi",
    value=f"ECE {gb_cal['Test_ECE']:.4f}",
    delta=f"Brier {gb_cal['Test_Brier']:.4f} | ~{gb_tune['Pred_Single_ms']:.1f} ms",
    border=True,
)

st.space("small")

# Ringkasan Masalah & Arsitektur Pipeline
left_col, right_col = st.columns(2)

with left_col:
    with st.container(border=True):
        st.subheader(":material/psychology: Urgensi & Rumusan Masalah")
        st.markdown(
            "- **Pengguna Sasaran:** Dosen Wali (intervensi personal berbasis SHAP lokal & simulasi *What-If*) "
            "serta Kaprodi/Unit Kemahasiswaan (alokasi sumber daya berbasis klaster persona `C1`–`C4`).\n"
            "- **Formulasi Target Biner Terjustifikasi:** Kelas positif `1 = Dropout` (1.421; 32,12%) melawan "
            "`0 = Non-Dropout` gabungan `Graduate` (2.209) + `Enrolled` (794), disertai stratifikasi 3 kelas asli "
            "dan analisis sensitivitas khusus sub-kelompok transisi `Enrolled`.\n"
            "- **Jendela Emas Peringatan Dini:** Studi ablasi temporal membuktikan akhir **Semester 1 (`T1`)** "
            "memberikan lonjakan diskriminasi terbesar (`Val ROC-AUC 0,7925 → 0,8817`; `+0,0892`), "
            "sementara Semester 2 (`T2`) memantapkan ketajaman prediksi (`0,9009`)."
        )

with right_col:
    with st.container(border=True):
        st.subheader(":material/science: Arsitektur Pipeline End-to-End")
        pipeline_df = pd.DataFrame(
            [
                {"Tahap": "Akuisisi & Audit Data", "Komponen Utama": "UCI ID 697 (4.424 × 37), 0 missing, 0 duplikat, split 70/15/15"},
                {"Tahap": "Prapemrosesan & FE", "Komponen Utama": "12 fitur domain (T0/T1/T2), log1p, StandardScaler, OHE(min=20) → 129 fitur"},
                {"Tahap": "Verifikasi Matematis", "Komponen Utama": "Logistic Regression NumPy mandiri vs Scikit-Learn (r = 0,999999)"},
                {"Tahap": "Eksperimen Model", "Komponen Utama": "9 model supervised (CV5), K-Means K=4, PCA & Seleksi Embedded L1"},
                {"Tahap": "Optimasi & XAI", "Komponen Utama": "GB Tuned (t=0,24), TreeSHAP eksak (galat 7,1e-15), 3 Zona Risiko"},
            ]
        )
        st.table(
            pipeline_df,
            alt="Ringkasan lima tahap utama arsitektur pipeline pembelajaran mesin DropoutML",
        )

# 3 Zona Operasional Peringatan Dini
st.subheader(":material/shield: Kerangka Zona Risiko Terkalibrasi (Validasi Test Set, n = 664)")
z_cols = st.columns(3)
zones_info = [
    (
        "Zona Hijau — Risiko Rendah (< 24%)",
        "61,90% mahasiswa (n = 411)",
        "Prediksi rata-rata **6,42%** vs Dropout aktual **6,08%** (75,67% Graduate). "
        "Tindakan: pemantauan akademik reguler.",
        "success",
    ),
    (
        "Zona Kuning — Pantauan Menengah (24%–49%)",
        "7,98% mahasiswa (n = 53)",
        "Prediksi rata-rata **37,25%** vs Dropout aktual **32,08%** dan **45,28% Enrolled**. "
        "Tindakan: *check-in* proaktif Dosen Wali & tutor.",
        "warning",
    ),
    (
        "Zona Merah — Intervensi Prioritas (≥ 50%)",
        "30,12% mahasiswa (n = 200)",
        "Prediksi rata-rata **87,11%** vs Dropout aktual **86,00%** (hanya 4,00% Graduate). "
        "Tindakan: konseling intensif akademik & finansial segera.",
        "error",
    ),
]
for col, (title, count_txt, body, status) in zip(z_cols, zones_info):
    with col:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(count_txt)
            getattr(st, status)(body)

st.info(
    "**Panduan Navigasi & Etika Penggunaan:** Gunakan bilah navigasi di bagian atas untuk menelusuri "
    "**Dataset**, **Exploration**, **Modelling**, **Evaluation**, mencoba prediksi individu + SHAP lokal + "
    "simulator *What-If* pada menu **Prediction**, serta membaca sintesis rekomendasi pada **Conclusion**. "
    "Seluruh keluaran model bersifat **probabilistik non-kausal** sebagai alat bantu keputusan (*decision support*), "
    "bukan pengganti penilaian akademik dan kemanusiaan Dosen Wali.",
    icon=":material/info:",
)
