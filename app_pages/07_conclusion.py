"""Halaman 7 — Conclusion: Sintesis Temuan RQ1–RQ6, Rekomendasi Kebijakan, Keterbatasan & Riset Lanjutan."""

from __future__ import annotations

import pandas as pd
import streamlit as st

st.caption(
    "Sintesis jawaban empiris atas enam pertanyaan penelitian (RQ1–RQ6), kontribusi ilmiah (K1–K4), "
    "rekomendasi kebijakan operasional bagi Dosen Wali dan Kaprodi, serta keterbatasan penelitian secara jujur."
)

# Ringkasan Jawaban RQ1–RQ6
st.subheader(":material/summarize: Sintesis Jawaban Pertanyaan Penelitian (RQ1–RQ6)")
rq_items = [
    (
        "RQ1 — Kinerja Komparatif 9 Algoritma Supervised (Tahap 7 & 9)",
        "Algoritma berbasis *gradient boosted trees* (**XGBoost** `CV5 ROC-AUC 0,9293` & **Gradient Boosting Tuned** "
        "`CV5 ROC-AUC 0,9289`, `Val F1 0,7631`, `Test F1 0,8309`, `Test ROC-AUC 0,9371`) secara konsisten mengungguli "
        "model berbasis jarak (`k-NN`), probabilistik (`Naive Bayes`), maupun pohon tunggal (`Decision Tree`). "
        "**Logistic Regression ElasticNet (Tuned)** menunjukkan kesenjangan bias–varians paling stabil (`Gap 0,0632`, "
        "`Test ROC-AUC 0,9401`) sehingga ideal sebagai model pembanding transparan.",
    ),
    (
        "RQ2 — Dampak Prapemrosesan, Fitur Domain & Integrasi Hibrida (Tahap 5 & 8)",
        "12 fitur rekayasa domain mendominasi daya prediktif: 6 dari 10 fitur terbaik menurut *Mutual Information* "
        "serta 5 dari 6 fitur teratas menurut TreeSHAP berasal dari fitur domain baru (`failed_units_sem2`, "
        "`pass_rate_sem2`, `financial_risk_score`). Reduksi dimensi **PCA** justru menurunkan F1 model pohon (`-0,034`), "
        "sedangkan **Seleksi Embedded L1** meningkatkan k-NN sebesar `+0,031` F1. Klaster **K-Means (K = 4)** paling "
        "bernilai sebagai lapisan segmentasi persona kebijakan.",
    ),
    (
        "RQ3 — Jendela Waktu Peringatan Dini Optimal (Tahap 9)",
        "Studi ablasi temporal (`T0 → T1 → T2`) membuktikan **Akhir Semester 1 (`T1`)** sebagai jendela emas "
        "peringatan dini: penambahan performa Semester 1 melonjakkan Validation ROC-AUC sebesar **+0,0892** "
        "(`0,7925 → 0,8817`) dan mencapai Test ROC-AUC **0,9234**—cukup tajam untuk memicu pendampingan sebelum "
        "mahasiswa memasuki tahun kedua.",
    ),
    (
        "RQ4 — Optimasi Ambang Keputusan Cost-Sensitive & Sensitivitas Enrolled (Tahap 9)",
        "Menggeser ambang keputusan dari `t = 0,50` ke **`t = 0,24`** menurunkan jumlah mahasiswa putus studi yang "
        "terlewat (False Negative) sebesar **40,5%** (`42 → 25`, Test Recall meningkat dari `80,37%` ke `88,32%`). "
        "Mayoritas False Positive (`71,43%` pada `t = 0,50`) berasal dari kelompok transisi `Enrolled` yang memang "
        "layak memperoleh *check-in* preventif berbiaya rendah.",
    ),
    (
        "RQ5 — Profil Persona Mahasiswa Hasil Unsupervised Clustering (Tahap 8)",
        "K-Means `K = 4` (`Silhouette = 0,3357`) mengungkap empat persona berimplikasi taktis berbeda: **`C1`** "
        "(80,15% DO — krisis finansial + kemerosotan Sem. 2), **`C2`** (79,34% DO — kolaps akademik sejak Sem. 1), "
        "**`C3`** (21,47% DO — mahasiswa dewasa usia 28,7 th berprestasi stabil), dan **`C4`** (11,01% DO — mayoritas "
        "stabil dengan 98,1% SPP lancar).",
    ),
    (
        "RQ6 — Keterjelasan Lokal/Global TreeSHAP & Kalibrasi Probabilitas (Tahap 10)",
        "Triangulasi Built-in, Permutation Importance, dan TreeSHAP (galat aditivitas `7,11e-15`) mengonfirmasi "
        "konsistensi tiga faktor utama: `failed_units_sem2`, `pass_rate_sem2` (dengan efek tebing tajam pada "
        "kelulusan `< 60%`), dan ketepatan pembayaran SPP (`Tuition fees up to date`). Probabilitas model "
        "terkalibrasi sangat baik (`Test Brier 0,0818`, `Test ECE 0,0267`) mendukung 3 zona risiko operasional.",
    ),
]

for title, answer in rq_items:
    with st.expander(title, expanded=True):
        st.markdown(answer)

st.space("small")

# Rekomendasi Operasional untuk Dosen Wali & Kaprodi
st.subheader(":material/school: Rekomendasi Kebijakan Operasional (Dosen Wali & Kaprodi)")
sop_df = pd.DataFrame(
    [
        {
            "Sasaran / Pemicu": "Jendela Evaluasi Akhir Semester 1 (T1)",
            "Aktor Utama": "Kaprodi & Bagian Akademik",
            "Tindakan Operasional Konkret": "Jalankan skrining massal risiko putus studi segera setelah nilai Semester 1 rilis (ROC-AUC 0,9234).",
        },
        {
            "Sasaran / Pemicu": "Zona Merah (Prob ≥ 50%) & Persona C1",
            "Aktor Utama": "Dosen Wali & Biro Kemahasiswaan",
            "Tindakan Operasional Konkret": "Konseling terpadu akademik–finansial: cicilan/penundaan UKT, prioritas beasiswa darurat, & rencana remedial SKS.",
        },
        {
            "Sasaran / Pemicu": "Persona C2 (Nol Lulus Sem. 1) & Pass Rate < 60%",
            "Aktor Utama": "Dosen Wali & Klinik Belajar",
            "Tindakan Operasional Konkret": "Asesmen adaptasi perkuliahan, tutor sebaya wajib, serta evaluasi kesesuaian minat program studi.",
        },
        {
            "Sasaran / Pemicu": "Zona Kuning (Prob 24%–49%) & Persona C3",
            "Aktor Utama": "Dosen Wali",
            "Tindakan Operasional Konkret": "Check-in personal ringan (15 menit) dan penyesuaian fleksibilitas bimbingan bagi mahasiswa dewasa/pekerja.",
        },
        {
            "Sasaran / Pemicu": "Risiko Silent Dropout (Zona Hijau namun Keluar)",
            "Aktor Utama": "Dosen Wali & Unit Konseling",
            "Tindakan Operasional Konkret": "Sediakan kanal konseling psikososial sukarela; jangan mengandalkan skor ML semata sebagai jaminan retensi.",
        },
    ]
)
st.table(
    sop_df,
    alt="Matriks rekomendasi operasional peringatan dini berdasarkan zona risiko dan persona mahasiswa",
)

# Keterbatasan & Agenda Riset Lanjutan
lcol, rcol = st.columns(2)
with lcol:
    with st.container(border=True):
        st.subheader(":material/warning: Keterbatasan Penelitian (Jujur & Transparan)")
        st.markdown(
            "1. **Domain Shift Geografis & Kurikuler:** Dataset berasal dari institusi pendidikan tinggi di Portugal "
            "(skala nilai 0–20 dan kode prodi lokal). Implementasi langsung di universitas Indonesia (skala IPK 0–4, "
            "sistem SKS/UKT) wajib melalui pelatihan ulang (*retraining*) dan kalibrasi lokal.\n"
            "2. **Fenomena *Silent Dropouts*:** 100% False Negative pada ambang `t = 0,24` (`n = 25`) adalah mahasiswa "
            "bernilai baik dan SPP lancar yang tetap putus studi karena faktor eksternal tak tercatat (kesehatan, "
            "pindah universitas, ekonomi mendadak).\n"
            "3. **Sensitivitas Status `Enrolled`:** Penggabungan `Enrolled` ke kelas `Non-Dropout` merupakan aproksimasi "
            "*right-censored*; sebagian mahasiswa `Enrolled` berpotensi lulus terlambat atau keluar pada semester lanjutan.\n"
            "4. **Sifat Asosiatif (Non-Kausal):** Nilai TreeSHAP dan simulasi *What-If* mencerminkan asosiasi statistik, "
            "bukan estimasi dampak kausal (*Average Treatment Effect*)."
        )

with rcol:
    with st.container(border=True):
        st.subheader(":material/science: Kontribusi Ilmiah (K1–K4) & Riset Lanjutan")
        st.markdown(
            "**Empat Kontribusi Utama:**\n"
            "- **K1:** Kerangka pipeline bebas *data leakage* dengan 12 fitur domain pendidikan tinggi.\n"
            "- **K2:** Bukti empiris jendela waktu optimal `T1` (Akhir Semester 1) via ablasi temporal.\n"
            "- **K3:** Arsitektur hibrida K-Means Persona (`C1`–`C4`) + Klasifikasi terkalibrasi + ambang cost-sensitive.\n"
            "- **K4:** Integrasi XAI TreeSHAP eksak + simulator *What-If* dalam aplikasi web interaktif siap pakai.\n\n"
            "**Agenda Riset Lanjutan:**\n"
            "- Validasi eksternal menggunakan data SIAKAD/LMS Indonesia (log kehadiran & aktivitas e-learning).\n"
            "- Pemodelan *survival analysis* (waktu hingga putus studi) untuk menangani data *right-censored* `Enrolled`.\n"
            "- Audit keadilan (*fairness audit*) antar-gender dan status ekonomi serta evaluasi kausal (*causal ML*)."
        )
