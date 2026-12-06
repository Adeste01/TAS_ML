# LOGBOOK PENELITIAN INDIVIDUAL
**Mata Kuliah:** BD003 – Machine Learning / RPS MR-446 (S2 Sains Data, FSM UKSW, Ganjil 2026/2027)  
**Topik Terpilih:** Sistem Peringatan Dini Risiko Putus Studi dan Segmentasi Profil Akademik Mahasiswa Menggunakan Pembelajaran Mesin Terjelaskan (*Predict Students' Dropout and Academic Success*, UCI ID 697)

---

## Catatan 01 — Tahap 1: Audit Referensi, Pemilihan Topik, dan Finalisasi Formulasi Masalah
- **Tanggal:** 6 Desember 2026
- **Aktivitas yang Dilaksanakan:**
  1. Memeriksa isi seluruh berkas otoritatif di direktori kerja: `TES_AKHIR_SEMESTER_MLSem1_2627_Revisi.pdf` (14 halaman), `Instrumen_Asesmen_TAS_MR446danBD003_ML.xlsx` (3 lembar kerja, 25 indikator CPMK), `Dashboard untuk breastcancer darri web _.docx`, `BreastML.ipynb` (119 sel), dan `ContohDashboardTAS/BreastML_Dashboard_Source.zip`.
  2. Mengidentifikasi berkas `RPS_BD003_Machine_Learning(1).pdf` / `RPS_MR446_Machine_Learning(1).pdf` tidak tersedia di direktori kerja (pemetaan pertemuan 1–16 tetap tersedia pada halaman 13 PDF TAS).
  3. Mengidentifikasi perbedaan minor label bukti asesmen pada I1.4, I1.5, dan I5.4 antara dokumen PDF (pertanggungjawaban tertulis) dan berkas Excel (presentasi/live coding/demonstrasi), sehingga diputuskan luaran proyek disiapkan optimal untuk asesmen tertulis sekaligus siap dipresentasikan.
  4. Mengevaluasi 5 kandidat topik penelitian terbuka bebas perangkat keras mahal (UCI ID 697, 560, 597, 468, dan 529) serta menghindari dataset dengan jebakan data sintetis/target leakage (seperti UCI ID 544 Obesity).
  5. Menetapkan pilihan final pada **Opsi 1** (*Predict Students' Dropout and Academic Success*, UCI ID 697, CC BY 4.0) dengan formulasi utama klasifikasi biner (`Dropout` vs `Non-Dropout`) dan menyusun spesifikasi final Tahap 1 pada `docs/Tahap_01_Formulasi_Masalah.md`.
- **Kendala & Penyelesaian:**
  - *Kendala teknis sementara saat membaca berkas Excel/DOCX:* Perintah `python` pada lingkungan *shell* memunculkan *Access is denied* (kemungkinan alias Windows Store/izin lingkungan), sehingga pemeriksaan berkas dilakukan menggunakan modul .NET PowerShell secara langsung; kesiapan lingkungan Python aktual akan diperiksa dan dikonfirmasi sebelum eksekusi eksperimen pada Tahap 3.
  - *Kendala pemilihan desain target:* Dataset UCI ID 697 memiliki 3 kelas (`Dropout`, `Enrolled`, `Graduate`). Diputuskan merumuskan tugas utama sebagai klasifikasi biner (`Dropout` vs `Non-Dropout`) agar seluruh 4.424 observasi dipertahankan, selaras dengan kebutuhan keputusan intervensi dini, serta mendukung analisis *ROC-AUC*, *PR-AUC*, *binary log-loss* NumPy, dan optimasi ambang batas, disertai rencana uji sensitivitas khusus terhadap sub-kelompok `Enrolled` pada Tahap 9.
- **Verifikasi:** Metadata publikasi deskriptor data (Realinho et al., 2022, *Data*, MDPI, DOI: `10.3390/data7110146`) dan lisensi CC BY 4.0 (UCI ID 697, DOI: `10.24432/C5MC89`) telah diverifikasi. Pemeriksaan fisik CSV akan dilaksanakan pada Tahap 3.
- **Status Tahap 1:** `VALIDATED` (menunggu persetujuan eksplisit mahasiswa untuk melanjutkan ke Tahap 2).

---

## Catatan 02 — Pengesahan Tahap 1 & Pelaksanaan Tahap 2: Kajian Pustaka dan Celah Penelitian
- **Tanggal:** 6 Desember 2026
- **Status Tahap 1:** `COMPLETED` (disetujui secara eksplisit oleh mahasiswa untuk melanjutkan ke Tahap 2).
- **Aktivitas yang Dilaksanakan pada Tahap 2:**
  1. Menelusuri dan memverifikasi 15 referensi ilmiah *peer-reviewed* (melampaui ketentuan minimal 10 referensi pada Soal 1 TAS) lintas 5 pilar: teori retensi pendidikan tinggi (Tinto, 1975), studi dataset utama UCI ID 697 (Martins et al., 2021; Realinho et al., 2022), prediksi putus studi & *Explainable ML* (Kemper et al., 2020; Behr et al., 2020; Segura et al., 2022; Niyogisubizo et al., 2022; Krüger et al., 2023; Villar & de Andrade, 2024), klasterisasi pendidikan tinggi & validasi klaster (Rousseeuw, 1987; Wahyudin et al., 2025), serta fondasi metodologis ML, *data leakage*, dan *SHAP* (Breiman, 2001; Chen & Guestrin, 2016; Lundberg & Lee, 2017; Kapoor & Narayanan, 2023).
  2. Melakukan verifikasi silang daftar penulis, tahun terbit, nama jurnal/prosiding, volume, nomor, halaman, serta DOI untuk seluruh 15 referensi guna memastikan tidak ada sitasi fiktif.
  3. Menyusun matriks sintesis penelitian terdahulu, merumuskan 4 celah penelitian (*research gaps*) utama, membangun kerangka teoretis terpadu yang menjembatani Model Integrasi Mahasiswa Tinto (1975) dengan arsitektur *Machine Learning* terjelaskan, serta memetakan 4 kontribusi penelitian ke tahap pembuktian eksperimental.
  4. Menyimpan dokumen lengkap Tahap 2 pada `docs/Tahap_02_Kajian_Pustaka.md`.
- **Kendala & Penyelesaian:**
  - *Kendala verifikasi bibliografi:* Ditemukan variasi judul buku prosiding WorldCIST 2021 dan daftar penulis pada ringkasan indeks sekunder untuk Behr et al. (2020) dan Martins et al. (2021). Dilakukan verifikasi ulang langsung terhadap metadata DOI (`10.1515/jbnst-2019-0006` dan `10.1007/978-3-030-72657-7_16`) sehingga judul buku resmi (*Trends and Applications in Information Systems and Technologies*, AISC Vol. 1365, hlm. 166–175) dan keempat penulis Behr et al. (Behr, Teguim Kamdjou, Giese, & Theune) terkonfirmasi akurat.
  - *Kendala akses teks penuh berbayar:* Beberapa artikel jurnal (seperti *Expert Systems with Applications* dan *Jahrbücher für Nationalökonomie und Statistik*) diakses melalui metadata terverifikasi, abstrak resmi, dan indeks ilmiah; keterbatasan ini dicatat secara transparan tanpa mengarang angka metrik yang tidak terverifikasi.
- **Status Tahap 2:** `VALIDATED` (menunggu persetujuan eksplisit mahasiswa untuk melanjutkan ke Tahap 3).

---

## Catatan 03 — Pengesahan Tahap 2 & Pelaksanaan Tahap 3: Akuisisi Dataset dan Pemahaman Data
- **Tanggal:** 6 Desember 2026
- **Status Tahap 2:** `COMPLETED` (disetujui secara eksplisit oleh mahasiswa untuk melanjutkan ke Tahap 3).
- **Aktivitas yang Dilaksanakan pada Tahap 3:**
  1. Memverifikasi instalasi Python lokal aktual (`D:\S2\python.exe`, Python **3.12.10**) beserta versi pustaka terpasang: `numpy 2.5.2`, `pandas 3.0.5`, `scipy 1.18.1`, `matplotlib 3.11.1`, `seaborn 0.13.2`, `scikit-learn 1.9.1`, `streamlit 1.65.0`, `joblib 1.6.0`, `nbformat 5.11.1`, `ipykernel 7.3.0`. Teridentifikasi `xgboost` dan `shap` belum terpasang (dicatat untuk instalasi sebelum Tahap 7 dan Tahap 10).
  2. Mengunduh arsip dataset resmi UCI ID 697 (`uci_697_raw.zip`, 533.344 bita, SHA-256 `E90E55FD65EC462AE283EBEB2CCA409319E3460ED898D8754F62FB35CC83A65D`), mengekstrak `data.csv` (533.230 bita, SHA-256 `3EF126DE5CEFFF26EB11FBB4237F1A1401CB64B488E2F1D598C23CEDEB4C45AE`), dan menyimpannya utuh di `data/raw/`.
  3. Menulis dan mengeksekusi skrip reproduksibel `src/stage03_data_understanding.py` untuk mengaudit dimensi (4.424 × 37), duplikat (0), missing values (0), BOM UTF-8 (`True`), pemisah `;`, anomali nama kolom (`'Daytime/evening attendance\t'` dan `'Nacionality'`), pemetaan tipe Pandas vs tipe semantik, serta distribusi target 3 kelas dan biner (rasio 2,11:1).
  4. Menghasilkan luaran `data/processed/data_dictionary.csv`, `outputs/stage03_summary.json`, `outputs/figures/fig03_target_distribution.png`, dan `docs/Tahap_03_Akuisisi_dan_Pemahaman_Data.md`.
- **Kendala & Penyelesaian:**
  - *Kendala akses interpreter Python di lingkungan terisolasi:* `D:\S2\python.exe` berada di direktori induk di luar folder ruang kerja sehingga perlu pemanggilan langsung ke jalur absolut.
  - *Kendala `Expand-Archive` PowerShell:* `Write-Progress` memunculkan error *console buffer*, diselesaikan dengan mengekstrak langsung melalui kelas .NET `System.IO.Compression.ZipFileExtensions`.
  - *Temuan format berkas mentah:* Berkas `data.csv` menggunakan pemisah titik koma (`;`), diawali UTF-8 BOM, dan memiliki karakter tab tersembunyi pada kolom ke-5 (`'Daytime/evening attendance\t'`). Ditangani dengan `sep=';'`, `encoding='utf-8-sig'`, dan `.strip()` hanya pada salinan kerja di memori tanpa mengubah berkas mentah.
- **Status Tahap 3:** `VALIDATED` (menunggu persetujuan eksplisit mahasiswa untuk melanjutkan ke Tahap 4).

---

## Catatan 04 — Pengesahan Tahap 3 & Pelaksanaan Tahap 4: Exploratory Data Analysis (EDA)
- **Tanggal:** 6 Desember 2026
- **Status Tahap 3:** `COMPLETED` (disetujui secara eksplisit oleh mahasiswa untuk melanjutkan ke Tahap 4).
- **Aktivitas yang Dilaksanakan pada Tahap 4:**
  1. Menulis dan mengeksekusi skrip `src/stage04_eda.py` terhadap seluruh 4.424 observasi untuk menghasilkan statistik deskriptif lengkap (19 fitur numerik + uji Mann-Whitney U), analisis *missing values* & nol bersyarat (*structural zero*), analisis *outlier* IQR & Z-score beserta perbandingan tingkat *dropout*, korelasi Pearson/Spearman & deteksi 11 pasangan multikolinearitas ($|r| \ge 0,70$), audit kategori langka (< 20 baris) pada 9 fitur nominal, serta profil 3 kelas asli (`Graduate` vs `Enrolled` vs `Dropout`).
  2. Menghasilkan 4 visualisasi ilmiah berbahasa Indonesia (`fig04_1`–`fig04_4`) serta tabel terstruktur CSV/JSON di `outputs/`.
  3. Memeriksa secara visual seluruh 4 gambar; ditemukan label batang pada panel kanan `fig04_2` sedikit berdekatan (`31,0%`/`32,3%`), lalu dilakukan penyesuaian jarak/ukuran font dan eksekusi ulang hingga rapi.
- **Temuan Ilmiah Utama:**
  - 100% nilai `grade == 0,0` (Sem. 1: 718 baris, *dropout* 79,39%; Sem. 2: 870 baris, *dropout* 83,56%) identik dengan `approved == 0` — bukan data hilang, melainkan sinyal kegagalan akademik krusial.
  - Penghapusan *outlier* IQR secara mekanis terbukti berbahaya karena mayoritas *outlier* pada nilai semester dan usia (> 34 tahun, *dropout* 53,74%) membawa sinyal risiko tertinggi.
  - Faktor finansial menunjukkan disparitas drastis: `Tuition fees up to date == 0` memiliki tingkat *dropout* **86,55%** (vs 24,74%), `Debtor == 1` sebesar **62,03%** (vs 28,28%), sedangkan penerima beasiswa hanya **12,19%** (vs 38,71%).
  - Teridentifikasi 11 pasangan multikolinearitas tinggi ($r$ hingga 0,9448) antar-semester yang menjadi dasar kuat untuk regularisasi L2, rekayasa fitur rasio/tren, serta PCA/seleksi fitur.
- **Status Tahap 4:** `VALIDATED` (menunggu persetujuan eksplisit mahasiswa untuk melanjutkan ke Tahap 5).

---

## Catatan 05 — Pengesahan Tahap 4 & Pelaksanaan Tahap 5: Data Preprocessing dan Feature Engineering
- **Tanggal:** 6 Desember 2026
- **Status Tahap 4:** `COMPLETED` (disetujui secara eksplisit oleh mahasiswa untuk melanjutkan ke Tahap 5).
- **Aktivitas yang Dilaksanakan pada Tahap 5:**
  1. Merancang modul reusable `src/preprocessing.py` (`DomainFeatureEngineer` + `build_preprocessor` + `create_stratified_splits`) yang menjaga konsistensi prapemrosesan bebas kebocoran data di seluruh Tahap 6–12.
  2. Membagi dataset secara terstratifikasi (70% Train = 3.096, 15% Validation = 664, 15% Test = 664) berdasarkan 3 kelas asli (`Graduate`, `Dropout`, `Enrolled`) dengan `random_state=42` dan menyimpan indeks permanen pada `data/processed/split_indices.json`.
  3. Mengimplementasikan 12 fitur rekayasa domain terkelompok per blok waktu (`T0`, `T1`, `T2`), `OneHotEncoder(min_frequency=20)` untuk 9 fitur nominal (menekan ekspansi dimensi dari 245 menjadi 129 fitur), `log1p + StandardScaler` pada fitur miring kanan, serta imputasi defensif di dalam `Pipeline`.
  4. Mengeksekusi `src/stage05_preprocessing_fe.py` dengan audit anti-leakage otomatis ($\max|\bar{x}_{\text{train}}|=1{,}47\times10^{-15}$ vs Val $0{,}0685$ dan Test $0{,}0860$; Test set tetap terkunci), menghasilkan dataset terproses (`train/val/test_processed.csv`), objek `models/preprocessor_stage05.joblib`, serta evaluasi dampak bertahap pada Validation set.
- **Kendala & Penyelesaian:**
  - *Kendala visualisasi pada `fig05_2`:* Pada inspeksi visual pertama, batas bawah sumbu-Y (`0,70`) memotong garis metrik *Recall* (`0,662`–`0,704`) sehingga label menumpuk di bawah sumbu-X. Diperbaiki dengan memperluas `ylim(0,60, 0,96)` dan memindahkan legenda ke atas (`ncol=4`), lalu dijalankan ulang dan diverifikasi ulang secara visual.
- **Temuan Utama Tahap 5:**
  - *Encoding* OHE nominal + `log1p` + scaling meningkatkan ROC-AUC validasi dari `0,8857` → `0,8955` dan PR-AUC dari `0,8265` → `0,8483`.
  - Penambahan 12 fitur domain mendorong PR-AUC validasi ke `0,8517` dan mendominasi 6 dari 10 peringkat teratas *Mutual Information* (`pass_rate_sem2` #1, `failed_units_sem2` #2).
  - Seleksi fitur *embedded* L1 (`41` fitur) menghasilkan Accuracy `0,8554`, Recall `0,7042`, dan F1-Score `0,7576` terbaik pada validasi, mengungguli seleksi *filter* Top-35 MI (`F1 0,7385`, `PR-AUC 0,8157`).
- **Status Tahap 5:** `VALIDATED` (menunggu persetujuan eksplisit mahasiswa untuk melanjutkan ke Tahap 6).

---

## Catatan 06 — Pengesahan Tahap 5 & Pelaksanaan Tahap 6: Landasan Matematis dan Implementasi NumPy Mandiri
- **Tanggal:** 6 Desember 2026
- **Status Tahap 5:** `COMPLETED` (disetujui secara eksplisit oleh mahasiswa untuk melanjutkan ke Tahap 6).
- **Aktivitas yang Dilaksanakan pada Tahap 6:**
  1. Merumuskan landasan matematis lengkap (variabel, fungsi objektif/kerugian, mekanisme belajar, hyperparameter, asumsi, kelebihan/keterbatasan) untuk *Logistic Regression* L2 serta keluarga algoritma Tahap 7–8 (*Decision Tree/RF*, *SVM*, *k-NN*, *Naive Bayes*, *Gradient Boosting/XGBoost*, *K-Means*, *Hierarchical Ward*, *PCA*, dan *Silhouette Score*).
  2. Mengimplementasikan kelas `LogisticRegressionNumPy` secara mandiri menggunakan NumPy murni (`src/numpy_logistic_regression.py`) dengan *numerically stable sigmoid*, *log-sum-exp binary cross-entropy*, gradien analitik, regularisasi L2 (tanpa penalti bias), momentum, dan metode `check_gradients_finite_diff`.
  3. Mengeksekusi verifikasi silang terhadap `scikit-learn` (`lbfgs`) via `src/stage06_math_numpy.py` pada data terproses Tahap 5 (`X_train` n=3.096, `X_val` n=664; `X_test` tetap terkunci).
- **Kendala & Penyelesaian:**
  - *Peringatan glif Unicode pada grafik `fig06_2`:* Font Arial tidak memuat karakter subscript Unicode `₂` pada label sumbu-Y (`||w||₂`). Diperbaiki dengan mengganti label menjadi mathtext Matplotlib `r"Norm L2 Vektor Bobot $\|\mathbf{w}\|_2$"` dan merender ulang `fig06_2` hingga bersih.
- **Temuan Utama Tahap 6:**
  - *Finite-difference gradient checking* lolos ketat ($\max|\Delta \nabla w| = 1{,}11 \times 10^{-10}$, $|\Delta \nabla b| = 9{,}44 \times 10^{-12}$).
  - Pada $C = 1{,}0$, implementasi NumPy mandiri menyamai `scikit-learn` dengan korelasi bobot $r = 0{,}99999891$, selisih objektif $1{,}47 \times 10^{-8}$, selisih probabilitas validasi maks. $1{,}95 \times 10^{-4}$, kesepakatan prediksi 100,00%, serta seluruh metrik validasi identik hingga 4 desimal (Acc `0,8479`, Recall `0,6901`, F1 `0,7443`, ROC-AUC `0,8947`, PR-AUC `0,8518`).
  - Uji sensitivitas $C \in \{0{,}01, 0{,}1, 1{,}0, 10{,}0\}$ membuktikan efek penyusutan bobot L2 ($\|\mathbf{w}\|_2$: 1,14 → 6,43) sekaligus mengungkap fenomena *condition number*: saat penalti melemah ($C=10$), metode orde-pertama (GD) konvergen jauh lebih lambat dibanding L-BFGS (314 iterasi, 0,47 dtk vs 8.000 iterasi, 6,26 dtk). Selain itu, $C=0{,}1$ meningkatkan F1 validasi ke `0,7626`.
- **Status Tahap 6:** `VALIDATED` (menunggu persetujuan eksplisit mahasiswa untuk melanjutkan ke Tahap 7).

---

## Catatan 07 — Pengesahan Tahap 6 & Pelaksanaan Tahap 7: Eksperimen Komparatif Supervised Learning
- **Tanggal:** 6 Desember 2026
- **Status Tahap 6:** `COMPLETED` (disetujui secara eksplisit oleh mahasiswa untuk melanjutkan ke Tahap 7).
- **Aktivitas yang Dilaksanakan pada Tahap 7:**
  1. Memasang pustaka `xgboost 3.4.1` dan `shap 0.54.1` pada lingkungan Python lokal (`D:\S2\python.exe`).
  2. Menulis dan menjalankan `src/stage07_supervised_experiments.py` yang mengevaluasi **9 model** (*Baseline Dummy Majority*, *Logistic Regression*, *Decision Tree*, *Random Forest*, *SVM RBF*, *k-NN*, *Gaussian Naive Bayes*, *Gradient Boosting*, dan *XGBoost*) di dalam `Pipeline` bebas *data leakage* pada partisi konsisten `70/15/15` + *Stratified 5-Fold CV* di dalam `X_train`.
  3. Menghasilkan tabel hasil lengkap (`outputs/stage07_supervised_results.csv`), ringkasan JSON, dan 3 visualisasi ilmiah (`fig07_1`–`fig07_3`).
- **Kendala & Penyelesaian:**
  - *Peringatan depresiasi `scikit-learn 1.9.1`:* `SVC(probability=True)` menampilkan `FutureWarning` (akan diganti `CalibratedClassifierCV` pada versi 1.11); dicatat untuk pemeliharaan kode di Tahap 9/12 tanpa memengaruhi keabsahan hasil.
  - *Tumpang tindih label grafik:* Audit visual menemukan legenda panel kanan `fig07_1` menimpa titik `Baseline` dan anotasi `Gradient Boosting`/`SVM (RBF)` bertabrakan pada `fig07_3`. Keduanya telah diperbaiki posisinya dan dirender ulang hingga bersih.
- **Temuan Utama Tahap 7:**
  - `XGBoost` menempati peringkat #1 pada *5-Fold CV* (`F1 0,8039 ± 0,0176`, `ROC-AUC 0,9293 ± 0,0066`, `PR-AUC 0,8909`) dan `Validation` (`ROC-AUC 0,9007`, `PR-AUC 0,8530`, `Recall 0,7136`) dengan waktu latih CPU hanya `0,814` detik.
  - `Logistic Regression` sangat kompetitif (`Test ROC-AUC 0,9415` #1, `Test PR-AUC 0,9128` #1, `CV5 F1 0,7935` #2, waktu latih `0,273` dtk), mengonfirmasi efektivitas rekayasa fitur Tahap 5.
  - `Decision Tree` default menunjukkan *overfitting* berat (`Train F1 1,0000` vs `Val F1 0,6313`), sementara `Baseline Dummy` membuktikan jebakan *Accuracy* (`67,92%` namun `Recall 0%`).
- **Status Tahap 7:** `VALIDATED` (menunggu persetujuan eksplisit mahasiswa untuk melanjutkan ke Tahap 8).

---

## Catatan 08 — Pengesahan Tahap 7 & Pelaksanaan Tahap 8: Unsupervised Learning, Reduksi Dimensi (PCA), dan Integrasi Metode
- **Tanggal:** 6 Desember 2026
- **Status Tahap 7:** `COMPLETED` (disetujui secara eksplisit oleh mahasiswa untuk melanjutkan ke Tahap 8).
- **Aktivitas yang Dilaksanakan pada Tahap 8:**
  1. Menulis dan menjalankan `src/stage08_unsupervised_dimred.py` pada data latih ($n=3.096$, 100% *unsupervised* tanpa label target saat *fitting*) meliputi evaluasi *K-Means* ($K=2\dots10$: Elbow WCSS, *Silhouette*, *Davies-Bouldin*, *Calinski-Harabasz*), *Hierarchical Clustering Ward* + dendrogram terpotong, *PCA* pada 129 fitur, serta 18 skenario *5-Fold Stratified CV* bebas kebocoran data yang membandingkan 3 keluarga algoritma (`XGBoost`, `Logistic Regression`, `k-NN`) lintas 6 rezim fitur (`Full`, `+KMeans`, `PCA 90%`, `PCA 95%`, `Seleksi L1`, `L1 + KMeans`).
  2. Menghasilkan 4 grafik ilmiah (`fig08_1`–`fig08_4`) dan 3 tabel CSV + JSON ringkasan.
- **Kendala & Penyelesaian:**
  - *Inkonsistensi inisialisasi K-Means (`n_init=20` vs `n_init=30`):* Audit visual terhadap `fig08_1` menemukan bahwa pada eksekusi awal, loop $K=2\dots10$ memakai `n_init=20` (`Sil=0,2056` di $K=4$) sedangkan model final memakai `n_init=30` (`Sil=0,3357` di $K=4$). Segera disinkronkan menggunakan `n_init=30` secara konsisten di seluruh $K=2\dots10$ dan menggunakan kembali tepat model $K=4$ dari loop; hasilnya memperlihatkan plato jelas di $K=4$ (`0,3357`) sebelum jatuh ke `0,2200` di $K=5$. Label `95% -> 46 PC` pada `fig08_4` juga digeser agar bebas menimpa garis kurva.
- **Temuan Utama Tahap 8:**
  - *K-Means* ($K=4$, `Sil=0,3357`, mengungguli Ward `0,1820`, `ARI=0,4117`) menemukan 4 persona risiko yang sangat bermakna tanpa pernah melihat target: `C1` (Risiko Ganda Finansial & Kemerosotan Sem. 2: **80,15%** *dropout*), `C2` (Kolaps Akademik Akut sejak Sem. 1: **79,34%** *dropout*), `C3` (Mahasiswa Dewasa Usia 28,7 th Berprestasi Stabil: **21,47%** *dropout*), dan `C4` (Mayoritas Stabil & Berisiko Rendah: **11,01%** *dropout*).
  - **PCA (90% = 29 PC; 95% = 46 PC)** menurunkan kinerja `XGBoost` (`CV5 F1` turun dari `0,8039` → `0,7701`) dan `Logistic Regression` karena merotasi sumbu fitur asli sehingga merusak potongan *axis-aligned* pohon dan membuang sinyal kategorikal ekor; sebaliknya sedikit membantu `k-NN`.
  - **Seleksi Fitur *Embedded L1* (~41 fitur)** jauh mengungguli PCA: menaikkan `k-NN` CV5 F1 (`0,7231` → `0,7544`, Val F1 `0,6887` → `0,7249`), meningkatkan `Logistic Regression` (`CV5 AUC 0,9212`, `Val F1 0,7576`), dan menjaga `XGBoost` nyaris identik pada sepertiga dimensi.
  - **Integrasi fitur klaster K-Means** membantu model lokal (`k-NN` Val F1 `+1,56%`), tetapi tidak menambah performa CV5 pada `XGBoost`/`Logistic Regression` — membuktikan nilai utama klasterisasi adalah **pengetahuan segmentasi persona strategis** pada *dashboard*, bukan sekadar penambah fitur prediktif.
- **Status Tahap 8:** `VALIDATED` (menunggu persetujuan eksplisit mahasiswa untuk melanjutkan ke Tahap 9).

---

## Catatan 09 — Pengesahan Tahap 8 & Pelaksanaan Tahap 9: Evaluasi, Validasi, dan Optimasi Model Lanjutan
- **Tanggal:** 6 Desember 2026
- **Status Tahap 8:** `COMPLETED` (disetujui secara eksplisit oleh mahasiswa untuk melanjutkan ke Tahap 9).
- **Aktivitas yang Dilaksanakan pada Tahap 9:**
  1. Menulis dan menjalankan `src/stage09_evaluation_optimization.py` mencakup *Hyperparameter Tuning* 4 kandidat utama (*XGBoost*, *Gradient Boosting*, *Logistic Regression ElasticNet*, *Random Forest*) via 5-Fold Stratified CV pada `X_train`, optimasi ambang berbasis biaya pada Validation Set, *Learning Curves*, *Error Analysis* & sensitivitas sub-kelompok `Enrolled`, *Early-Stage Temporal Ablation* (`T0/T1/T2`), *Component Ablation*, efisiensi komputasi, uji *robustness* (derau Gaussian, *missing values* acak 5–20%, multi-seed), serta penyimpanan model final `models/best_model_stage09.joblib` (510,9 KB).
- **Kendala Kritis Terdeteksi & Modifikasi Kode Mandiri (Bukti Soal 8 butir v / Indikator I1.5):**
  - *Temuan bug subtil pada uji Robustness Missing Values:* Pada eksekusi pertama, skor *0% missing* menyimpang (`0,8879` alih-alih `0,9000`). Investigasi menemukan bahwa ketika DataFrame dikonversi ke `float` untuk menampung `NaN`, fungsi `_cast_to_str()` pada `src/preprocessing.py` mengubah kode nominal integer `9254` menjadi `"9254.0"`, sehingga tidak cocok dengan kategori `"9254"` hasil `.fit()` pada `OneHotEncoder`!
  - *Perbaikan kode (`src/preprocessing.py`):* Memodifikasi `_cast_to_str()` agar menormalisasi bilangan *float* bernilai bulat (`9254.0` → `"9254"`) secara kanonik. Pasca perbaikan, skor *0% missing* tepat kembali ke **`0,9000`** (`GB`) dan **`0,8937`** (`LR`), sekaligus mencegah bug produksi pada aplikasi Streamlit Tahap 11–12.
  - *Polesan grafik `fig09_4`:* Memperbaiki penempatan anotasi saat kurva `GB` dan `LR` saling menyilang pada $\sigma=0{,}30$ dan *missing* 10%–20%.
- **Temuan Utama Tahap 9:**
  - `Gradient Boosting (Tuned)` meraih peringkat #1 CV5 ROC-AUC (`0,9289 ± 0,0073`), Val ROC-AUC `0,9000`, Val F1 `0,7631`, dan Test F1 `0,8309` (Acc `89,46%`, Test ROC-AUC `0,9371`), dengan kestabilan multi-seed luar biasa (`Test 0,9371 ± 0,0010`).
  - Optimasi ambang peringatan dini ($t = 0{,}24$ dari Validation) memangkas *False Negative* Test sebesar 40,5% (`42 → 25`) dan mengangkat *Test Recall* dari `80,37%` → `88,32%`.
  - **71,43%** *False Positives* di $t=0{,}50$ berasal dari sub-kelompok transisi `Enrolled`; tanpa `Enrolled`, performa Test mencapai `ROC-AUC 0,9593`, `PR-AUC 0,9577`, dan `Precision 95,56%`. Sementara 100% *False Negatives* ($n=25$ di $t=0{,}24$) memiliki SPP lancar dan nilai rata-rata 12,95 (*silent/non-academic dropout*).
  - *Temporal Ablation* membuktikan **Akhir Semester 1 (`T1`)** sebagai jendela emas intervensi dini (`Val ROC-AUC` melonjak `+0,0892` dari `0,7925` → `0,8817`).
- **Status Tahap 9:** `VALIDATED` (menunggu persetujuan eksplisit mahasiswa untuk melanjutkan ke Tahap 10).

---

## Catatan 10 — Pengesahan Tahap 9 & Pelaksanaan Tahap 10: Interpretabilitas Model (Explainable AI & Kalibrasi)
- **Tanggal:** 6 Desember 2026
- **Status Tahap 9:** `COMPLETED` (disetujui secara eksplisit oleh mahasiswa untuk melanjutkan ke Tahap 10).
- **Aktivitas yang Dilaksanakan pada Tahap 10:**
  1. Menulis dan mengeksekusi `src/stage10_interpretability_shap.py` pada model terbaik tersimpan (`models/best_model_stage09.joblib`) dan `Test Set` ($n = 664$) mencakup *Built-in Feature Importance*, *Permutation Importance* (15 ulangan pada ruang terproses 129 fitur & ruang input mentah 36 fitur), *TreeSHAP* global dan lokal (4 kasus kontras TP/TN/FP/FN), serta kalibrasi probabilitas (*Brier Score*, *ECE*, dan validasi 3 zona risiko operasional).
  2. Menghasilkan 3 tabel CSV, `stage10_summary.json`, dan 4 grafik ilmiah (`fig10_1`–`fig10_4`), seluruhnya diaudit secara visual dan lolos rapi tanpa tumpang tindih.
- **Temuan Utama Tahap 10:**
  - Aditivitas eksak *TreeSHAP* terverifikasi hingga presisi mesin (`7,11 × 10⁻¹⁵`).
  - Ketiga metode global sepakat pada Top 3: `failed_units_sem2` (`|SHAP|=0,616`), `pass_rate_sem2` (`0,593`), dan `Tuition fees up to date` (`0,322`); 5 dari 6 fitur teratas SHAP adalah fitur rekayasa domain Tahap 5.
  - Perbandingan *Permutation Importance* ruang terproses vs input mentah mengungkap efek substitusi multikolinear (`2nd sem approved` menyumbang `-0,1587` Test ROC-AUC saat diacak di tingkat pipeline mentah).
  - Plot ketergantungan SHAP mengungkap tebing non-linear kritis pada **`pass_rate_sem2 ≈ 0,60`**.
  - Model terkalibrasi sangat baik (`Test Brier 0,0818`, `Test ECE 0,0267`), memvalidasi akurasi 3 zona risiko operasional *dashboard*: Zona Hijau `<0,24` (pred 6,4% vs aktual 6,1% dropout), Zona Kuning `0,24–0,49` (pred 37,3% vs aktual 32,1%; 45,3% `Enrolled`), dan Zona Merah `≥0,50` (pred 87,1% vs aktual 86,0% dropout).
  - Penegasan ketat non-kausalitas dan keterbatasan *silent dropout* pada kasus FN lokal (`p=0,037`).
- **Status Tahap 10:** `COMPLETED` (disetujui secara eksplisit oleh mahasiswa untuk melanjutkan ke Tahap 11).

---

## Catatan 11 — Pengesahan Tahap 10 & Pelaksanaan Tahap 11: Aplikasi dan Dashboard Pembelajaran Mesin (Streamlit 1.65.0)
- **Tanggal:** 6 Desember 2026
- **Status Tahap 10:** `COMPLETED` (disetujui secara eksplisit oleh mahasiswa untuk melanjutkan ke Tahap 11).
- **Aktivitas yang Dilaksanakan pada Tahap 11:**
  1. Membangun modul inferensi dan validasi murni Python `src/inference.py` (memuat `best_model_stage09.joblib`, `tuned_lr_stage09.joblib`, `kmeans_persona_stage08.joblib`, `model_metadata.json`, dan `shap.TreeExplainer`; menyediakan validasi domain 36 fitur, klasifikasi 3 zona risiko, atribusi lokal SHAP/linear, 4 profil uji sintetis, serta simulator *What-If* non-kausal).
  2. Membangun aplikasi web multipage Streamlit 1.65.0 dengan struktur `streamlit_app.py`, `app_utils.py`, tema terang/gelap `.streamlit/config.toml`, dan 7 menu wajib pada `app_pages/`: `01_home.py`, `02_dataset.py`, `03_exploration.py`, `04_modelling.py`, `05_evaluation.py`, `06_prediction.py`, dan `07_conclusion.py` (0 penggunaan `use_container_width`, 0 `unsafe_allow_html`, seluruh widget data/grafik dilengkapi `alt=`).
  3. Menulis dan mengeksekusi pengujian otomatis *headless* `tests/test_stage11_app.py` menggunakan `streamlit.testing.v1.AppTest`.
- **Kendala & Perbaikan Fungsional Terverifikasi:**
  - Pengujian awal `AppTest` menangkap `KeyError: 'Test_ROCAUC'` pada `01_home.py` (kunci JSON aktual: `Test_ROCAUC_After`, `Test_F1_After`, `Test_Acc_After`) — segera diperbaiki.
  - Kunci widget simulator *What-If* pada `06_prediction.py` ditambahkan `pred_run_id` agar state simulator selalu sinkron saat berganti profil mahasiswa.
- **Hasil Verifikasi Tahap 11:**
  - `validate_student_input()` lolos 664/664 baris Test Set (0 penolakan palsu) dan menangkap masukan inkonsisten (`MK Lulus > MK Diambil`, usia/nilai di luar rentang, biner tidak valid) dengan pesan `st.error` formal tanpa *crash*.
  - `AppTest` lulus 100% (exit code 0, hasil di `outputs/stage11_apptest_summary.json`): 7/7 halaman bebas exception, prediksi Profil 1 menghasilkan `97,32%` (Zona `MERAH`, Klaster `C1`, 8 kontribusi TreeSHAP), simulasi *What-If* UI menurunkan risiko ke `27,49%`, Profil 3 menghasilkan `2,11%` (`GB`) & `1,37%` (`LR`), serta pengujian input invalid menampilkan banner kesalahan dengan 0 *unhandled exception*.
- **Status Tahap 11:** `COMPLETED` (disetujui secara eksplisit oleh mahasiswa untuk melanjutkan ke Tahap 12).

---

## Catatan 12 — Pengesahan Tahap 11 & Pelaksanaan Tahap 12: Basic MLOps dan Pengujian Aplikasi Menyeluruh
- **Tanggal:** 6 Desember 2026
- **Status Tahap 11:** `COMPLETED` (disetujui secara eksplisit oleh mahasiswa untuk melanjutkan ke Tahap 12).
- **Aktivitas yang Dilaksanakan pada Tahap 12:**
  1. Mengaudit versi pustaka terinstal pada `Python 3.12.10` dan menyusun berkas dependensi terkunci `requirements.txt` (17 pustaka terverifikasi), `.gitignore`, serta dokumentasi repositori formal `README.md`.
  2. Membangun modul pemantauan kesehatan model & deteksi *Data Drift* (`src/monitoring.py`) berbasis *Population Stability Index* (PSI), uji *Kolmogorov–Smirnov* (KS), evaluasi kalibrasi (*Brier Score* & *ECE*), serta manifest integritas SHA-256 seluruh artefak model.
  3. Menulis dan mengeksekusi rangkaian pengujian otomatis menyeluruh `tests/test_mlops_and_inference.py` mencakup persistensi/reloading model, reproduksi metrik Test Set, 4 profil uji baru (*unseen profiles*), 11 keluarga masukan tidak valid, 4 *boundary edge cases* (termasuk uji regresi perbaikan bug `_cast_to_str()` Tahap 9), serta uji simulasi *drift* sehat vs krisis.
  4. Menyimpan artefak baseline `models/drift_baseline_stage12.json`, laporan uji `outputs/stage12_test_report.json`, serta Rencana Pemeliharaan Model & Pemantauan *Drift* dalam `docs/Tahap_12_MLOps_Dasar_dan_Pengujian.md`.
- **Hasil Verifikasi Tahap 12:**
  - `tests/test_mlops_and_inference.py`: **7/7 grup uji lulus** (`9,02 detik`, 0 kegagalan, 0 error).
  - Reproduksi eksak model tersimpan `best_model_stage09.joblib`: `Test ROC-AUC = 0,9371`, `Test F1 (t=0,50) = 0,8309`, `Test Recall (t=0,24) = 0,8832`, varians pengulangan `0,0`.
  - 4 profil baru terverifikasi beserta Top-3 *TreeSHAP*: Profil 1 (`97,32%` MERAH/C1), Profil 2 (`47,25%` KUNING/C4), Profil 3 (`2,11%` HIJAU/C4), Profil 4 (`13,14%` GB vs `40,55%` LR).
  - Pemantauan *drift* terverifikasi: `Test Set` sehat mencatat **`STABIL`** (`max PSI = 0,02309`, `prediction PSI = 0,01886`, kalibrasi `SEHAT` `ECE = 0,02673`), sedangkan kohort krisis simulasi memicu **`ALERT_DRIFT_SIGNIFIKAN`** (`max PSI = 14,153`, `prediction PSI = 8,04659`, 7 sinyal terdeteksi).
- **Status Tahap 12:** `COMPLETED` (disetujui secara eksplisit oleh mahasiswa untuk melanjutkan ke Tahap 13).

---

## Catatan 13 — Pengesahan Tahap 12 & Pelaksanaan Tahap 13: Pertanggungjawaban Ilmiah Individual (Soal 8), Refleksi Individual, dan Executable Jupyter Notebook
- **Tanggal:** 6 Desember 2026
- **Status Tahap 12:** `COMPLETED` (disetujui secara eksplisit oleh mahasiswa untuk melanjutkan ke Tahap 13).
- **Aktivitas yang Dilaksanakan pada Tahap 13:**
  1. Menulis generator `src/build_stage13_notebook.py` dan mengeksekusi penuh *Executable Jupyter Notebook* `notebooks/TAS_DropoutML_EndToEnd.ipynb` (19 sel: 10 markdown + 9 sel kode) melalui `jupyter nbconvert --to notebook --execute --inplace` sehingga seluruh tabel, metrik, dan grafik bias–varians (`outputs/figures/fig13_1_hyperparam_bias_variance.png`) tertanam secara autentik.
  2. Menjalankan eksperimen modifikasi hyperparameter terkontrol (Bukti Soal 8 butir iii) pada 7 konfigurasi `max_depth` (`1, 2, 4, 7`) dan `learning_rate` (`0,01; 0,05; 0,15; 0,35`) yang tersimpan pada `outputs/stage13_hyperparam_experiment.csv`.
  3. Menyusun dokumen lengkap `docs/Laporan_Pertanggungjawaban_Ilmiah_Soal8.md` (Luaran Wajib #7, mencakup 9 butir Soal 8 i–ix secara menyeluruh), `docs/Refleksi_Individual.md` (Luaran Wajib #9), dan ringkasan `docs/Tahap_13_Pertanggungjawaban_Ilmiah_dan_Notebook.md`.
- **Kendala & Perbaikan Terverifikasi:**
  - Eksekusi perdana notebook menangkap `TypeError` pada pemanggilan `LogisticRegressionNumPy(..., random_state=...)` (signature aktual tidak memakai `random_state` dan metode verifikasi bernama `check_gradients_finite_diff` dengan atribut `weights_`) serta `SyntaxWarning` escape LaTeX pada sel markdown 4 — keduanya segera diperbaiki.
  - Audit visual pada `fig13_1_hyperparam_bias_variance.png` mendeteksi legenda subplot kanan menumpuk titik `Train F1 = 1,00` di `lr = 0,35` — posisi legenda digeser ke ruang kosong di antara kurva (`bbox_to_anchor=(0.70, 0.39)`) lalu notebook dieksekusi ulang penuh.
- **Temuan Utama Eksperimen Hyperparameter Tahap 13:**
  - Konfigurasi optimal produksi (`max_depth=4, lr=0,05`) mencapai puncak `Val ROC-AUC = 0,9000` (`Train F1 0,9089`, `Val F1 0,7631`, `Gap 0,1458`), mengungguli rezim *underfitting* (`max_depth=1`: `Val AUC 0,8900`, `Val F1 0,7442`; `lr=0,01`: `Val AUC 0,8870`) maupun rezim *overfitting* (`max_depth=7`: `Train F1 0,9975`, `Val AUC 0,8931`, `Gap 0,2431`; `lr=0,15–0,35`: `Train F1 0,9914–1,0000`, `Val AUC 0,8878–0,8908`).
- **Status Tahap 13:** `COMPLETED` (disetujui secara eksplisit oleh mahasiswa untuk melanjutkan ke Tahap 14).

---

## Catatan 14 — Pengesahan Tahap 13 & Pelaksanaan Tahap 14 (Tahap Akhir): Artikel Ilmiah Lengkap dan Audit 9 Luaran Wajib serta 25 Indikator CPMK
- **Tanggal:** 6 Desember 2026
- **Status Tahap 13:** `COMPLETED` (disetujui secara eksplisit oleh mahasiswa untuk melanjutkan ke Tahap 14).
- **Aktivitas yang Dilaksanakan pada Tahap 14:**
  1. Menyusun naskah lengkap artikel ilmiah berbahasa Indonesia standar jurnal Magister pada `docs/Artikel_Ilmiah_TAS_DropoutML.md` (~5.539 kata, Abstrak ID + Abstract EN, Bab 1–6 lengkap, 8 tabel terverifikasi, 15 referensi *peer-reviewed* ber-DOI valid — **Luaran Wajib #1**).
  2. Menulis dan mengeksekusi skrip audit konsistensi otomatis `src/stage14_final_audit.py` → `outputs/stage14_final_audit.json` yang memverifikasi keberadaan seluruh 9 Luaran Wajib, keutuhan SHA-256 `data/raw/data.csv`, 8 pemeriksaan konsistensi angka lintas Tahap 3–13, kelulusan 19 sel notebook ter-eksekusi, dan kelengkapan 15 DOI artikel.
  3. Menjalankan uji regresi akhir menyeluruh pada kedua suite otomatis pasca seluruh perbaikan terakhir (`tests/test_stage11_app.py` 7/7 halaman lulus & `tests/test_mlops_and_inference.py` 7/7 grup uji lulus dalam `6,19` detik).
  4. Menyusun dokumen audit final `docs/Tahap_14_Audit_Final_Luaran_dan_CPMK.md` berisi Matriks Audit 9 Luaran Wajib TAS dan Matriks Kepatuhan 25 Indikator CPMK (`I1.1`–`I5.5`, deskripsi sesuai `Instrumen_Asesmen_TAS_MR446danBD003_ML.xlsx`).
- **Hasil Verifikasi Akhir Proyek:**
  - `all_audit_passed = true`: 9/9 Luaran Wajib hadir & terverifikasi, 25/25 indikator CPMK terpenuhi, 0 inkonsistensi metrik, 0 error pada notebook & 2 suite pengujian otomatis.
  - Inventaris akhir proyek: 25 figur PNG (diaudit visual), 21 tabel CSV, 11 JSON, 6 artefak `models/`, 14 skrip `src/`, 7 halaman `app_pages/`, 2 suite `tests/`, 1 *executable notebook*, 17 dokumen `docs/`, `README.md`, `requirements.txt`, dan `LOGBOOK.md`.
- **Status Tahap 14:** `VALIDATED` — **Seluruh rangkaian 14 tahap TAS BD003 – Machine Learning / RPS MR-446 telah selesai dan siap disahkan/dikumpulkan.**
