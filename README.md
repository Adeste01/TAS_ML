# DropoutML UKSW — Sistem Peringatan Dini Risiko Putus Studi dan Segmentasi Profil Akademik Mahasiswa

> **Tugas Akhir Semester (TAS) Berbasis Riset — Program Magister Sains Data**
> Fakultas Sains dan Matematika, Universitas Kristen Satya Wacana (UKSW)
> Mata Kuliah: **BD003 – Machine Learning / RPS MR-446** | Semester Ganjil 2026/2027 (3 SKS)

---

## 1. Gambaran Umum Proyek
**DropoutML UKSW** merupakan sistem peringatan dini risiko putus studi (*student dropout early warning system*) dan segmentasi profil akademik mahasiswa berbasis **Explainable Machine Learning** serta pendekatan hibrida **Klasterisasi–Klasifikasi**. Seluruh alur kerja dirancang **bebas kebocoran data (*zero data leakage*)**, terkalibrasi secara probabilistik, dapat dijelaskan secara lokal via *TreeSHAP*, serta dapat dijalankan sepenuhnya pada laptop CPU standar.

- **Dataset Terbuka:** *Predict Students' Dropout and Academic Success* — UCI Machine Learning Repository **ID 697** (DOI: `10.24432/C5MC89`; Realinho et al., 2022, *Data* MDPI, DOI: `10.3390/data7110146`, Lisensi **CC BY 4.0**).
- **Ukuran Data:** 4.424 mahasiswa × 36 fitur prediktor + 1 variabel target (0 *missing value*, 0 duplikat), dibagi secara terstratifikasi 3 kelas asli menjadi **70% Train (3.096) / 15% Validation (664) / 15% Test (664)** (`random_state=42`).
- **Performa Model Utama (`Gradient Boosting Tuned`):**
  - `CV5 ROC-AUC`: **0,9289 ± 0,0073** | `Validation ROC-AUC`: **0,9000** | `Test ROC-AUC`: **0,9371** (`multi-seed: 0,9371 ± 0,0010`)
  - `Test Accuracy` (`t = 0,50`): **89,46%** | `Test F1`: **0,8309**
  - `Test Recall` Peringatan Dini (`t = 0,24`): **88,32%** (memangkas *False Negative* sebesar **40,5%** dari 42 menjadi 25 kasus)
  - Kalibrasi Probabilitas Test Set: **`Brier = 0,0818`**, **`ECE = 0,0267`** (mendukung 3 Zona Risiko: Hijau `< 24%`, Kuning `24%–49%`, Merah `≥ 50%`)
- **Model Pembanding Transparan:** `Logistic Regression ElasticNet Tuned` (`Test ROC-AUC = 0,9401`, kesenjangan bias–varians terkecil `Gap = 0,0632`).
- **Segmentasi Persona Unsupervised:** `K-Means (K = 4, Silhouette = 0,3357)` menemukan 4 persona akademik–finansial (`C1`: 80,15% DO, `C2`: 79,34% DO, `C3`: 21,47% DO, `C4`: 11,01% DO).

---

## 2. Struktur Repositori Proyek

```text
Proyek_TAS_DropoutML/
├── .streamlit/
│   └── config.toml                          # Tema akademik light/dark Streamlit 1.65.0
├── app_pages/                               # 7 halaman menu wajib aplikasi dashboard
│   ├── 01_home.py                           # Menu 1: Home (Ringkasan Eksekutif & KPI)
│   ├── 02_dataset.py                        # Menu 2: Dataset (Pratinjau, Kamus Data & Audit Split)
│   ├── 03_exploration.py                    # Menu 3: Exploration (EDA Interaktif & K-Means C1-C4)
│   ├── 04_modelling.py                      # Menu 4: Modelling (9 Model, Tuning, Hibrida & NumPy)
│   ├── 05_evaluation.py                     # Menu 5: Evaluation (Ambang, Ablasi T0-T2, XAI SHAP)
│   ├── 06_prediction.py                     # Menu 6: Prediction (Form Tervalidasi, SHAP & What-If)
│   └── 07_conclusion.py                     # Menu 7: Conclusion (RQ1-RQ6, SOP & Keterbatasan)
├── data/
│   ├── raw/                                 # Data mentah read-only (uci_697_raw.zip & data.csv)
│   └── processed/                           # Kamus data, split_indices.json & partisi terproses
├── models/                                  # Model tersimpan, metadata & baseline drift SHA-256
│   ├── best_model_stage09.joblib            # Gradient Boosting Tuned (Model Produksi Utama)
│   ├── tuned_lr_stage09.joblib              # Logistic Regression ElasticNet Tuned (Pembanding)
│   ├── kmeans_persona_stage08.joblib        # K-Means Persona K=4 + StandardScaler latih
│   ├── preprocessor_stage05.joblib          # ColumnTransformer bebas kebocoran data
│   ├── model_metadata.json                  # Parameter optimal, ambang & skema 36 kolom
│   └── drift_baseline_stage12.json          # Registry SHA-256 & baseline PSI/ECE Test Set
├── src/                                     # Kode sumber modular & eksperimen terstruktur
│   ├── preprocessing.py                     # Pipeline prapemrosesan & 12 fitur domain (0 leakage)
│   ├── numpy_logistic_regression.py         # Implementasi matematis Logistic Regression (NumPy)
│   ├── inference.py                         # Mesin inferensi produksi, validator, SHAP & What-If
│   ├── monitoring.py                        # Pemantauan Data Drift (PSI/KS) & kesehatan kalibrasi
│   ├── export_article_pdf.py                # Konverter 3 dokumen utama Markdown -> PDF A4 (STIX SVG)
│   └── stage03_.._stage14_*.py              # Skrip eksperimen & audit reproduktif Tahap 3–14
├── tests/                                   # Rangkaian pengujian otomatis MLOps & UI
│   ├── test_stage11_app.py                  # Uji fungsional headless 7 halaman (Streamlit AppTest)
│   └── test_mlops_and_inference.py          # Uji persistensi, 4 profil baru, invalid/edge & drift
├── outputs/                                 # 21 tabel CSV, ringkasan JSON & 26 figur ilmiah PNG (incl. diagram metodologi)
├── docs/                                    # Dokumen utama siap kumpul (PDF & MD) + sub-folder eksperimen
│   ├── Artikel_Ilmiah_TAS_DropoutML.pdf     # Luaran #1: Artikel ilmiah A4 siap cetak (6 figur tertanam, 15 DOI)
│   ├── Artikel_Ilmiah_TAS_DropoutML.md      # Sumber Markdown Artikel Ilmiah
│   ├── Laporan_Pertanggungjawaban_Ilmiah_Soal8.pdf  # Luaran #7: 9 butir Soal 8 (i–ix) format PDF
│   ├── Laporan_Pertanggungjawaban_Ilmiah_Soal8.md   # Sumber Markdown Laporan Soal 8
│   ├── Refleksi_Individual.pdf              # Luaran #9: Refleksi individual format PDF
│   ├── Refleksi_Individual.md               # Sumber Markdown Refleksi Individual
│   ├── Tahap_14_Audit_Final_Luaran_dan_CPMK.md      # Indeks Audit 9 Luaran Wajib & 25 Indikator CPMK
│   └── dokumentasi_eksperimen/              # Luaran #4: Laporan rinci Tahap 01 s.d. Tahap 13
├── notebooks/
│   └── TAS_DropoutML_EndToEnd.ipynb         # Luaran #2: Executable Jupyter Notebook end-to-end (19 sel)
├── app_utils.py                             # Utilitas caching Streamlit (@st.cache_resource/data)
├── streamlit_app.py                         # Titik masuk utama aplikasi web multipage
├── requirements.txt                         # Versi pustaka Python terverifikasi (pinned)
├── LOGBOOK.md                               # Catatan kronologis proses penelitian & perbaikan
└── README.md                                # Dokumentasi proyek ini
```

---

## 3. Persiapan Lingkungan dan Instalasi
Disarankan menggunakan **Python 3.12** dalam *virtual environment*:

```powershell
# 1. Buat dan aktifkan lingkungan virtual (opsional jika lingkungan sudah tersedia)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Instal seluruh pustaka dengan versi terverifikasi
pip install -r requirements.txt
```

---

## 4. Menjalankan Aplikasi Web Dashboard (Streamlit)
Jalankan perintah berikut dari direktori root `Proyek_TAS_DropoutML`:

```powershell
streamlit run streamlit_app.py
```
Atau menggunakan interpreter Python spesifik:
```powershell
& "D:\S2\python.exe" -m streamlit run streamlit_app.py
```
Aplikasi akan terbuka pada peramban (baku `http://localhost:8501`) menampilkan 7 menu navigasi di bagian atas: **Home**, **Dataset**, **Exploration**, **Modelling**, **Evaluation**, **Prediction**, dan **Conclusion**.

---

## 5. Menjalankan Pengujian Otomatis (MLOps & UI Verification)

1. **Uji Persistensi Model, 4 Profil Baru, Masukan Invalid/Edge Cases & Deteksi Drift (Tahap 12):**
   ```powershell
   python tests/test_mlops_and_inference.py
   ```
   Laporan terverifikasi disimpan ke `outputs/stage12_test_report.json` dan baseline drift ke `models/drift_baseline_stage12.json`.

2. **Uji Fungsional *Headless* 7 Halaman Aplikasi Streamlit (`AppTest` — Tahap 11):**
   ```powershell
   python tests/test_stage11_app.py
   ```
   Laporan terverifikasi disimpan ke `outputs/stage11_apptest_summary.json`.

---

## 6. Reproduksi Eksperimen Lengkap (Tahap 3–10)
Seluruh eksperimen bersifat deterministik (`random_state = 42`) dan dapat direproduksi berurutan:

```powershell
python src/stage03_data_understanding.py
python src/stage04_eda.py
python src/stage05_preprocessing_fe.py
python src/stage06_math_numpy.py
python src/stage07_supervised_experiments.py
python src/stage08_unsupervised_dimred.py
python src/stage09_evaluation_optimization.py
python src/stage10_interpretability_shap.py
```

---

## 7. Inventaris Artefak Model Tersimpan & Integritas (SHA-256)

| Berkas Artefak | Ukuran (Byte) | SHA-256 (16 Karakter Awal) | Peran |
| :--- | :---: | :---: | :--- |
| `models/best_model_stage09.joblib` | 523.164 | `4D7D49F2BE0AC038` | Model produksi utama (`Gradient Boosting Tuned`) |
| `models/tuned_lr_stage09.joblib` | 33.674 | `4F87744B9A3CE5DF` | Model pembanding transparan (`LR ElasticNet`) |
| `models/kmeans_persona_stage08.joblib` | 15.255 | `0634840DE504E7D8` | Segmentasi persona mahasiswa `K = 4` (`C1`–`C4`) |
| `models/preprocessor_stage05.joblib` | 31.976 | `15AF03B08692897F` | Pipeline prapemrosesan & 12 fitur domain |
| `models/model_metadata.json` | 1.751 | `0E7C5601CBD60A55` | Konfigurasi parameter, ambang (`0,24`), & 36 kolom |

---

## 8. Pemeliharaan Model & Pemantauan *Drift* (Ringkasan)
Detail lengkap protokol MLOps terdokumentasi pada `docs/Tahap_12_MLOps_Dasar_dan_Pengujian.md`. Secara ringkas:
- **Pemantauan *Data Drift* (Per Akhir Semester via `src/monitoring.py`):** Menghitung *Population Stability Index* (PSI) dan uji KS pada 11 fitur kunci + distribusi probabilitas prediksi. Ambang: `PSI < 0,10` (Stabil), `0,10–0,19` (Peringatan Ringan), `PSI ≥ 0,20` (*Alert Drift Signifikan*).
- **Pemantauan Kalibrasi & *Concept Drift* (Per Tahun Akademik):** Evaluasi *Expected Calibration Error* (`ECE`) dan *Brier Score* pasca status aktual mahasiswa rilis. Ambang: `ECE ≤ 0,05` (Sehat), `0,05–0,08` (Kalibrasi Ulang / *Platt-Isotonic*), `ECE > 0,08` (Pelatihan Ulang / *Retraining*).
- **Penafian Etis:** Seluruh prediksi probabilitas dan simulasi *What-If* merupakan **sistem pendukung keputusan non-kausal** dan tidak boleh digunakan sebagai keputusan administratif otomatis tanpa pertimbangan profesional Dosen Wali dan Kaprodi.
