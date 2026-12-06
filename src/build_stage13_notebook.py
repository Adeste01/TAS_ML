"""
Pembangun Executable Jupyter Notebook End-to-End (Luaran Wajib #2 & Bukti Soal 8 — Tahap 13)
Proyek TAS BD003 – Machine Learning / RPS MR-446 (S2 Sains Data, FSM UKSW)

Menghasilkan berkas `notebooks/TAS_DropoutML_EndToEnd.ipynb` yang bersih, terstruktur,
dan siap dieksekusi penuh (lokal maupun Google Colab) dari pemuatan data mentah hingga
evaluasi XAI, uji 4 kasus baru, eksperimen modifikasi hyperparameter (Soal 8 butir iii),
demonstrasi perbaikan bug `_cast_to_str()` (Soal 8 butir v), dan audit data drift MLOps.
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "TAS_DropoutML_EndToEnd.ipynb"


def build_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb["metadata"]["language_info"] = {
        "name": "python",
        "version": "3.12",
    }

    cells = []

    # ------------------------------------------------------------------
    # HEADER
    # ------------------------------------------------------------------
    cells.append(
        nbf.v4.new_markdown_cell(
            """# Sistem Peringatan Dini Risiko Putus Studi dan Segmentasi Profil Akademik Mahasiswa Menggunakan *Explainable Machine Learning* dan Pendekatan Hibrida Klasterisasi–Klasifikasi

**Tugas Akhir Semester (TAS) Berbasis Riset — Program Magister Sains Data**
- **Institusi:** Fakultas Sains dan Matematika, Universitas Kristen Satya Wacana (UKSW)
- **Mata Kuliah:** BD003 – Machine Learning / RPS MR-446 (Semester Ganjil 2026/2027, 3 SKS)
- **Dataset Terbuka:** *Predict Students' Dropout and Academic Success* — UCI Machine Learning Repository ID 697 (DOI: `10.24432/C5MC89`; Realinho et al., 2022, *Data* MDPI, Lisensi **CC BY 4.0**)

Notebook ini menyajikan eksekusi *end-to-end* yang sepenuhnya reproduktif (`random_state = 42`) dan bebas kebocoran data (*zero data leakage*), meliputi:
1. Akuisisi read-only, audit kualitas data, dan temuan EDA kunci.
2. Pembagian stratifikasi 70/15/15 dan verifikasi matematis anti-*leakage* pada *pipeline* prapemrosesan & 12 fitur domain.
3. Verifikasi implementasi matematis *Logistic Regression* dari nol (NumPy) melawan Scikit-Learn.
4. Ringkasan komparasi 9 model *supervised*, segmentasi persona K-Means (`K = 4`), dan optimasi model produksi (`Gradient Boosting Tuned`).
5. **Eksperimen Modifikasi Hyperparameter Terkontrol (Bukti Soal 8 butir iii):** analisis *underfitting* vs optimal vs *overfitting* pada `learning_rate` dan `max_depth`.
6. **Demonstrasi Sebelum vs Sesudah Perbaikan Bug `_cast_to_str()` (Bukti Soal 8 butir v).**
7. Explainable AI (*TreeSHAP* eksak), kalibrasi 3 zona risiko, **uji 4 profil mahasiswa baru (*unseen cases*)** + simulasi *What-If*, serta audit *Data Drift* MLOps (PSI/KS/ECE)."""
        )
    )

    # ------------------------------------------------------------------
    # CELL 1: SETUP & IMPORTS
    # ------------------------------------------------------------------
    cells.append(
        nbf.v4.new_markdown_cell("## 1. Konfigurasi Lingkungan dan Pemuatan Data Mentah (*Read-Only*)")
    )
    cells.append(
        nbf.v4.new_code_cell(
            """from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid", context="notebook")

# Deteksi direktori root proyek secara adaptif (mendukung eksekusi dari root maupun folder notebooks/)
cwd = Path.cwd().resolve()
PROJECT_ROOT = cwd.parent if cwd.name == "notebooks" else cwd
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from preprocessing import (
    ALL_ENGINEERED_COLS,
    RANDOM_STATE,
    build_preprocessor,
    create_stratified_splits,
    load_raw_dataset,
)
from numpy_logistic_regression import LogisticRegressionNumPy
from inference import DropoutPredictor, get_preset_profiles, validate_student_input
from monitoring import evaluate_calibration_health, evaluate_cohort_drift

print(f"Project root : {PROJECT_ROOT}")
print(f"Python       : {sys.version.split()[0]} | NumPy {np.__version__} | Pandas {pd.__version__}")

X_all, y_bin_all, y_3c_all = load_raw_dataset()
print(f"Dimensi data : {X_all.shape[0]:,} baris x {X_all.shape[1]} fitur prediktor")
print(f"Missing total: {int(X_all.isna().sum().sum())} | Duplikat: {int(X_all.duplicated().sum())}")
print("\\nDistribusi 3 Kelas Asli:")
print(y_3c_all.value_counts().to_frame("Jumlah").assign(Persen=lambda d: (d["Jumlah"] / len(y_3c_all) * 100).round(2)))
print("\\nDistribusi Target Biner (1 = Dropout, 0 = Non-Dropout [Graduate + Enrolled]):")
print(y_bin_all.value_counts().to_frame("Jumlah").assign(Persen=lambda d: (d["Jumlah"] / len(y_bin_all) * 100).round(2)))"""
        )
    )

    # ------------------------------------------------------------------
    # CELL 2: EDA RINGKAS & TEMUAN DOMAIN
    # ------------------------------------------------------------------
    cells.append(
        nbf.v4.new_markdown_cell(
            "## 2. Audit Domain & Temuan Kunci *Exploratory Data Analysis* (Tahap 4)"
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            """# Verifikasi 3 temuan struktural terpenting pada data mentah:
# (1) Dampak ketepatan pembayaran SPP; (2) Korespondensi grade==0 <-> approved==0; (3) Profil 3 kelas asli
df_eda = X_all.copy()
df_eda["Target_3Kelas"] = y_3c_all
df_eda["Target_Dropout"] = y_bin_all

spp_rate = df_eda.groupby("Tuition fees up to date")["Target_Dropout"].agg(["count", "mean"])
spp_rate["dropout_pct"] = (spp_rate["mean"] * 100).round(2)
print("=== Tingkat Dropout menurut Status Pembayaran SPP (0=Menunggak, 1=Lancar) ===")
print(spp_rate[["count", "dropout_pct"]])

s1_zero_match = int(((df_eda["Curricular units 1st sem (grade)"] == 0) == (df_eda["Curricular units 1st sem (approved)"] == 0)).all())
s2_zero_match = int(((df_eda["Curricular units 2nd sem (grade)"] == 0) == (df_eda["Curricular units 2nd sem (approved)"] == 0)).all())
s2_zero_do_pct = df_eda.loc[df_eda["Curricular units 2nd sem (approved)"] == 0, "Target_Dropout"].mean() * 100
print(f"\\nKorespondensi eksak 100% (grade==0 <=> approved==0): Sem. 1 = {bool(s1_zero_match)} | Sem. 2 = {bool(s2_zero_match)}")
print(f"Tingkat Dropout mahasiswa dengan 0 MK lulus Sem. 2 (n={(df_eda['Curricular units 2nd sem (approved)']==0).sum()}): {s2_zero_do_pct:.2f}%")

summary_3c = df_eda.groupby("Target_3Kelas")[[
    "Age at enrollment",
    "Tuition fees up to date",
    "Curricular units 1st sem (approved)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
]].mean().round(2)
print("\\nRata-rata Profil Lintas 3 Kelas Asli (Memperlihatkan Enrolled di Zona Transisi):")
print(summary_3c)"""
        )
    )

    # ------------------------------------------------------------------
    # CELL 3: STRATIFIED SPLIT & BUKTI ANTI-LEAKAGE
    # ------------------------------------------------------------------
    cells.append(
        nbf.v4.new_markdown_cell(
            "## 3. Pembagian Data Stratifikasi 70/15/15 & Pembuktian Bebas *Data Leakage* (Tahap 5)"
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            """splits = create_stratified_splits(X_all, y_bin_all, y_3c_all, random_state=RANDOM_STATE)
saved_splits = json.loads((PROJECT_ROOT / "data" / "processed" / "split_indices.json").read_text(encoding="utf-8"))
assert np.array_equal(splits["train"], np.array(saved_splits["train"])), "Indeks Train harus 100% identik!"
assert np.array_equal(splits["val"], np.array(saved_splits["val"])), "Indeks Validation harus 100% identik!"
assert np.array_equal(splits["test"], np.array(saved_splits["test"])), "Indeks Test harus 100% identik!"

X_train = X_all.iloc[splits["train"]].reset_index(drop=True)
y_train = y_bin_all.iloc[splits["train"]].values
X_val = X_all.iloc[splits["val"]].reset_index(drop=True)
y_val = y_bin_all.iloc[splits["val"]].values
X_test = X_all.iloc[splits["test"]].reset_index(drop=True)
y_test = y_bin_all.iloc[splits["test"]].values

# Fit pipeline prapemrosesan HANYA pada X_train (0 leakage)
prep = build_preprocessor(list(X_train.columns), use_feature_engineering=True, encode_nominal=True, min_frequency=20)
X_train_proc = prep.fit_transform(X_train)
X_val_proc = prep.transform(X_val)
X_test_proc = prep.transform(X_test)
fnames = list(prep.named_steps["column_transform"].get_feature_names_out())

# Audit numerik anti-leakage pada kolom numerik terstandarisasi (num_skew__ & num_reg__)
scaled_idx = [i for i, n in enumerate(fnames) if n.startswith(("num_skew__", "num_reg__"))]
max_mean_train = float(np.max(np.abs(X_train_proc[:, scaled_idx].mean(axis=0))))
max_mean_val = float(np.max(np.abs(X_val_proc[:, scaled_idx].mean(axis=0))))
max_mean_test = float(np.max(np.abs(X_test_proc[:, scaled_idx].mean(axis=0))))

print(f"Ukuran partisi : Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
print(f"Dimensi fitur  : 36 asli -> +12 rekayasa domain -> {X_train_proc.shape[1]} terproses (OHE min_freq=20)")
print(f"Bukti Anti-Leakage StandardScaler (max |mean| kolom terstandarisasi):")
print(f"  - Train      : {max_mean_train:.2e}  (tepat ~0 karena di-fit di Train)")
print(f"  - Validation : {max_mean_val:.4f}    (tidak nol -> statistik Val tidak bocor ke scaler)")
print(f"  - Test       : {max_mean_test:.4f}    (tidak nol -> statistik Test tidak bocor ke scaler)")"""
        )
    )

    # ------------------------------------------------------------------
    # CELL 4: LANDASAN MATEMATIS & IMPLEMENTASI NUMPY MANDIRI
    # ------------------------------------------------------------------
    cells.append(
        nbf.v4.new_markdown_cell(
            r"""## 4. Verifikasi Matematis *Logistic Regression* dari Nol (NumPy) vs Scikit-Learn (Tahap 6)

Fungsi objektif *Binary Cross-Entropy* dengan regularisasi $L_2$ ($\lambda = 1 / (N \cdot C)$):
$$J(\mathbf{w}, b) = -\frac{1}{N} \sum_{i=1}^{N} \Big[ y_i \ln \hat{p}_i + (1 - y_i)\ln(1 - \hat{p}_i) \Big] + \frac{1}{2 N C}\|\mathbf{w}\|_2^2, \quad \hat{p}_i = \sigma(\mathbf{w}^\top \mathbf{x}_i + b)$$
Gradien analitis:
$$\nabla_{\mathbf{w}} J = \frac{1}{N} \mathbf{X}^\top (\hat{\mathbf{p}} - \mathbf{y}) + \frac{1}{NC}\mathbf{w}, \qquad \frac{\partial J}{\partial b} = \frac{1}{N}\sum_{i=1}^{N}(\hat{p}_i - y_i)$$"""
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            """# 1. Uji kesesuaian gradien analitis melawan finite difference numerik
np_lr = LogisticRegressionNumPy(C=1.0, learning_rate=0.5, momentum=0.8, max_iter=8000, tol=1e-9)
gcheck = np_lr.check_gradients_finite_diff(X_train_proc[:100], y_train[:100], eps=1e-6, seed=RANDOM_STATE)
print("Finite-Difference Gradient Check:")
print(f"  max|err_w| = {gcheck['max_abs_error_w']:.2e} | abs_err_b = {gcheck['abs_error_b']:.2e} | Lolos (<1e-7): {gcheck['passed_1e_7']}")

# 2. Latih model NumPy mandiri dan bandingkan dengan Scikit-Learn L-BFGS (C = 1.0)
np_lr.fit(X_train_proc, y_train)
sk_lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=RANDOM_STATE)
sk_lr.fit(X_train_proc, y_train)

w_corr = float(np.corrcoef(np_lr.weights_, sk_lr.coef_.ravel())[0, 1])
p_val_np = np_lr.predict_proba(X_val_proc)[:, 1]
p_val_sk = sk_lr.predict_proba(X_val_proc)[:, 1]
pred_agree = float(np.mean((p_val_np >= 0.5) == (p_val_sk >= 0.5)) * 100)

print(f"\\nVerifikasi NumPy vs Scikit-Learn (129 fitur, C = 1.0):")
print(f"  Korelasi Pearson bobot (w) : {w_corr:.8f}")
print(f"  Kesepakatan prediksi Val   : {pred_agree:.2f}%")
print(f"  Val ROC-AUC (NumPy vs SKL) : {roc_auc_score(y_val, p_val_np):.4f} vs {roc_auc_score(y_val, p_val_sk):.4f}")
print(f"  Val F1      (NumPy vs SKL) : {f1_score(y_val, p_val_np>=0.5):.4f} vs {f1_score(y_val, p_val_sk>=0.5):.4f}")"""
        )
    )

    # ------------------------------------------------------------------
    # CELL 5: RINGKASAN 9 MODEL SUPERVISED & 4 PERSONA K-MEANS
    # ------------------------------------------------------------------
    cells.append(
        nbf.v4.new_markdown_cell(
            "## 5. Ringkasan Eksperimen 9 Model *Supervised* (Tahap 7) & 4 Persona K-Means (Tahap 8)"
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            """df_sup = pd.read_csv(PROJECT_ROOT / "outputs" / "stage07_supervised_results.csv")
df_personas = pd.read_csv(PROJECT_ROOT / "outputs" / "stage08_cluster_personas.csv")

print("=== Ringkasan 9 Model Supervised (Diurutkan menurut CV5 ROC-AUC) ===")
display_cols = ["Model", "CV5_ROCAUC_Mean", "CV5_F1_Mean", "Val_ROCAUC", "Val_F1", "Test_ROCAUC", "Test_F1", "Gap_Train_Val_F1"]
print(df_sup[display_cols].sort_values("CV5_ROCAUC_Mean", ascending=False).to_string(index=False))

print("\\n=== Empat Persona Akademik K-Means (K = 4, Silhouette = 0,3357 pada Train Set) ===")
print(df_personas[["Klaster", "Jumlah_n", "Proporsi_Pct", "Dropout_Rate_Pct", "Pct_SPP_Lancar", "Mean_PassRate_S1", "Mean_PassRate_S2"]].to_string(index=False))"""
        )
    )

    # ------------------------------------------------------------------
    # CELL 6: EKSPERIMEN MODIFIKASI HYPERPARAMETER TERKONTROL (SOAL 8 BUTIR iii)
    # ------------------------------------------------------------------
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 6. Eksperimen Modifikasi Hyperparameter Terkontrol (Bukti Soal 8 Butir iii)

Untuk membuktikan pemahaman empiris terhadap keseimbangan *bias–variance* pada model terbaik (`Gradient Boosting`), dilakukan eksperimen terkontrol terhadap dua hyperparameter paling kritis:
1. **`max_depth`** (`1`, `2`, `4` [optimal], `7`) dengan `learning_rate = 0,05` — mengamati transisi dari *high-bias/underfitting* ke *high-variance/overfitting*.
2. **`learning_rate`** (`0,01`, `0,05` [optimal], `0,15`, `0,35`) dengan `max_depth = 4` — mengamati efek ukuran langkah *boosting* terhadap generalisasi `Validation Set`."""
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            """hp_configs = [
    ("Depth-Sweep: max_depth=1 (Underfit/Stump)", 220, 0.05, 1, 5, 0.8),
    ("Depth-Sweep: max_depth=2 (Dangkal)", 220, 0.05, 2, 5, 0.8),
    ("Optimal Produksi: max_depth=4, lr=0,05", 220, 0.05, 4, 5, 0.8),
    ("Depth-Sweep: max_depth=7 (Kompleks/Overfit)", 220, 0.05, 7, 5, 0.8),
    ("LR-Sweep: lr=0,01 (Terlalu Lambat)", 220, 0.01, 4, 5, 0.8),
    ("LR-Sweep: lr=0,15 (Agresif)", 220, 0.15, 4, 5, 0.8),
    ("LR-Sweep: lr=0,35 (Sangat Agresif/Overfit)", 220, 0.35, 4, 5, 0.8),
]

hp_rows = []
for label, n_est, lr, depth, min_leaf, sub in hp_configs:
    clf = GradientBoostingClassifier(
        n_estimators=n_est,
        learning_rate=lr,
        max_depth=depth,
        min_samples_leaf=min_leaf,
        subsample=sub,
        random_state=RANDOM_STATE,
    )
    clf.fit(X_train_proc, y_train)
    p_tr = clf.predict_proba(X_train_proc)[:, 1]
    p_va = clf.predict_proba(X_val_proc)[:, 1]
    tr_f1 = f1_score(y_train, p_tr >= 0.5)
    va_f1 = f1_score(y_val, p_va >= 0.5)
    va_auc = roc_auc_score(y_val, p_va)
    hp_rows.append(
        {
            "Konfigurasi": label,
            "learning_rate": lr,
            "max_depth": depth,
            "Train_F1": round(float(tr_f1), 4),
            "Val_F1": round(float(va_f1), 4),
            "Val_ROCAUC": round(float(va_auc), 4),
            "Gap_Train_Val_F1": round(float(tr_f1 - va_f1), 4),
        }
    )

df_hp = pd.DataFrame(hp_rows)
df_hp.to_csv(PROJECT_ROOT / "outputs" / "stage13_hyperparam_experiment.csv", index=False, encoding="utf-8-sig")
print("=== Hasil Eksperimen Modifikasi Hyperparameter Gradient Boosting ===")
print(df_hp.to_string(index=False))

# Visualisasi Trade-off Bias-Variance
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
depth_df = df_hp[df_hp["learning_rate"] == 0.05].sort_values("max_depth")
axes[0].plot(depth_df["max_depth"], depth_df["Train_F1"], marker="o", lw=2.2, label="Train F1", color="#1D4ED8")
axes[0].plot(depth_df["max_depth"], depth_df["Val_F1"], marker="s", lw=2.2, label="Validation F1", color="#DC2626")
axes[0].plot(depth_df["max_depth"], depth_df["Val_ROCAUC"], marker="^", lw=2.0, ls="--", label="Validation ROC-AUC", color="#16A34A")
axes[0].axvline(4, color="#64748B", ls=":", lw=1.4, label="Optimal (depth=4)")
axes[0].set_title("Pengaruh max_depth (lr = 0,05)")
axes[0].set_xlabel("max_depth")
axes[0].set_ylabel("Skor Metrik")
axes[0].set_ylim(0.70, 1.02)
axes[0].legend(fontsize=8.5)

lr_df = df_hp[df_hp["max_depth"] == 4].sort_values("learning_rate")
axes[1].plot(lr_df["learning_rate"], lr_df["Train_F1"], marker="o", lw=2.2, label="Train F1", color="#1D4ED8")
axes[1].plot(lr_df["learning_rate"], lr_df["Val_F1"], marker="s", lw=2.2, label="Validation F1", color="#DC2626")
axes[1].plot(lr_df["learning_rate"], lr_df["Val_ROCAUC"], marker="^", lw=2.0, ls="--", label="Validation ROC-AUC", color="#16A34A")
axes[1].axvline(0.05, color="#64748B", ls=":", lw=1.4, label="Optimal (lr=0,05)")
axes[1].set_title("Pengaruh learning_rate (max_depth = 4)")
axes[1].set_xlabel("learning_rate")
axes[1].set_ylabel("Skor Metrik")
axes[1].set_ylim(0.70, 1.03)
axes[1].legend(fontsize=8.5, loc="center", bbox_to_anchor=(0.70, 0.39), framealpha=0.96)

fig.suptitle("Analisis Empiris Modifikasi Hyperparameter Gradient Boosting (Bias vs Variance)", fontweight="bold")
plt.tight_layout()
fig.savefig(PROJECT_ROOT / "outputs" / "figures" / "fig13_1_hyperparam_bias_variance.png", dpi=180, bbox_inches="tight")
plt.show()"""
        )
    )

    # ------------------------------------------------------------------
    # CELL 7: DEMONSTRASI SEBELUM VS SESUDAH PERBAIKAN BUG _cast_to_str (SOAL 8 BUTIR v)
    # ------------------------------------------------------------------
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 7. Demonstrasi Sebelum vs Sesudah Perbaikan Bug `_cast_to_str()` (Bukti Soal 8 Butir v)

Saat uji *robustness missing values* pada Tahap 9, ditemukan bahwa konversi DataFrame ke `float` mengubah kode nominal integer seperti `9254` menjadi `"9254.0"`, sehingga tidak dikenali oleh `OneHotEncoder` yang dilatih pada string `"9254"`. Sel berikut membuktikan dampak perbaikan kode kanonik pada `src/preprocessing.py`."""
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            """from preprocessing import _cast_to_str

sample_codes_float = np.array([9500.0, 9254.0, 1.0, np.nan], dtype=object)

# Perilaku SEBELUM perbaikan (naif: .astype(str))
before_naive = sample_codes_float.astype(str)
# Perilaku SESUDAH perbaikan (_cast_to_str kanonik pada src/preprocessing.py)
after_fixed = _cast_to_str(sample_codes_float)

print("Input kode nominal setelah casting float :", sample_codes_float.tolist())
print("SEBELUM perbaikan (.astype(str))         :", before_naive.tolist(), " -> mismatch dengan '9500'!")
print("SESUDAH perbaikan (_cast_to_str kanonik) :", after_fixed.tolist(), " -> 100% konsisten!")

# Bukti dampak pada model produksi tersimpan (Val Set integer vs float-casted):
best_model = joblib.load(PROJECT_ROOT / "models" / "best_model_stage09.joblib")
auc_int = roc_auc_score(y_val, best_model.predict_proba(X_val)[:, 1])
auc_flt = roc_auc_score(y_val, best_model.predict_proba(X_val.astype(float))[:, 1])
print(f"\\nVerifikasi Val ROC-AUC (X_val int vs X_val float): {auc_int:.6f} vs {auc_flt:.6f} (selisih = {abs(auc_int - auc_flt):.2e})")"""
        )
    )

    # ------------------------------------------------------------------
    # CELL 8: XAI TREESHAP, UJI 4 PROFIL BARU & SIMULASI WHAT-IF (SOAL 8 BUTIR iv)
    # ------------------------------------------------------------------
    cells.append(
        nbf.v4.new_markdown_cell(
            "## 8. Explainable AI (*TreeSHAP* Eksak), Pengujian 4 Profil Baru (*Unseen*), & Simulasi *What-If*"
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            """predictor = DropoutPredictor()

# 1. Verifikasi performa Test Set & aditivitas eksak TreeSHAP
probs_test = predictor.best_model.predict_proba(X_test)[:, 1]
gb_prep = predictor.best_model.named_steps["preprocessor"]
gb_clf = predictor.best_model.named_steps["classifier"]
X_test_proc_prod = gb_prep.transform(X_test)
sv_test = predictor.gb_explainer.shap_values(X_test_proc_prod)
if isinstance(sv_test, list):
    sv_test = sv_test[1]
elif np.ndim(sv_test) == 3:
    sv_test = sv_test[:, :, 1]
max_add_err = float(np.max(np.abs(gb_clf.decision_function(X_test_proc_prod) - (predictor.gb_base_value + sv_test.sum(axis=1)))))

print(f"Test ROC-AUC (GB Tuned)     : {roc_auc_score(y_test, probs_test):.4f}")
print(f"Test F1 (t = 0,50)          : {f1_score(y_test, probs_test >= 0.50):.4f}")
print(f"Test Recall (t = 0,24)      : {recall_score(y_test, probs_test >= 0.24):.4f}")
print(f"Galat Aditivitas TreeSHAP   : {max_add_err:.2e}")

# 2. Pengujian 4 profil mahasiswa baru (unseen profiles)
presets = get_preset_profiles()
unseen_rows = []
for name, rec in presets.items():
    res_gb = predictor.predict_single(rec, threshold=0.24, model_key="gb")
    res_lr = predictor.predict_single(rec, threshold=0.24, model_key="lr")
    top1 = res_gb["explanation"]["top_contributions"][0]
    unseen_rows.append(
        {
            "Profil_Uji": name.split(" — ")[0],
            "GB_Prob_Pct": res_gb["probability_pct"],
            "Zona": res_gb["risk_zone"]["zone_code"],
            "Persona": res_gb["persona"]["cluster_code"],
            "LR_Prob_Pct": res_lr["probability_pct"],
            "Top1_SHAP": f"{top1['label_id']} ({top1['kontribusi_log_odds']:+.2f})",
        }
    )
df_unseen = pd.DataFrame(unseen_rows)
print("\\n=== Hasil Prediksi 4 Profil Mahasiswa Baru (Unseen Test Cases) ===")
print(df_unseen.to_string(index=False))

# 3. Simulasi What-If pada Profil 1 (Risiko Tinggi)
p1 = list(presets.values())[0]
wi = predictor.simulate_what_if(
    p1,
    overrides={
        "Tuition fees up to date": 1,
        "Debtor": 0,
        "Curricular units 2nd sem (approved)": 5,
        "Curricular units 2nd sem (grade)": 13.0,
    },
)
print(f"\\nSimulasi What-If Profil 1: {wi['before']['probability_pct']:.2f}% ({wi['before']['risk_zone']['zone_code']}) -> "
      f"{wi['after']['probability_pct']:.2f}% ({wi['after']['risk_zone']['zone_code']}) | Delta = {wi['delta_pct_points']:+.2f} poin %")
print("Catatan:", wi["disclaimer"])"""
        )
    )

    # ------------------------------------------------------------------
    # CELL 9: AUDIT DATA DRIFT & KALIBRASI MLOPS (TAHAP 12)
    # ------------------------------------------------------------------
    cells.append(
        nbf.v4.new_markdown_cell(
            "## 9. Verifikasi Kesehatan Kalibrasi dan Pemantauan *Data Drift* (MLOps Tahap 12)"
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            """probs_train = predictor.best_model.predict_proba(X_train)[:, 1]
drift_ok = evaluate_cohort_drift(X_train, X_test, probs_train, probs_test)
cal_ok = evaluate_calibration_health(y_test, probs_test)

print("=== Audit Kohort Sehat (Train vs Test Set) ===")
print(f"Status Drift     : {drift_ok['overall_status']} | Maks. PSI = {drift_ok['max_psi']:.5f} | PSI Prob = {drift_ok['prediction_drift']['psi']:.5f}")
print(f"Status Kalibrasi : {cal_ok['status']} | Brier = {cal_ok['brier_score']:.5f} | ECE = {cal_ok['ece']:.5f}")

# Verifikasi validator menolak masukan inkonsisten (approved > enrolled)
bad_rec = dict(p1)
bad_rec["Curricular units 2nd sem (enrolled)"] = 5
bad_rec["Curricular units 2nd sem (approved)"] = 9
ok_bad, errs_bad = validate_student_input(bad_rec)
print(f"\\nUji Validator Masukan Invalid (approved=9 > enrolled=5): valid={ok_bad}")
print("Pesan Error:", errs_bad[0])"""
        )
    )

    nb["cells"] = cells
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK_PATH)
    print(f"Notebook berhasil dibuat: {NOTEBOOK_PATH} ({len(cells)} sel)")
    return NOTEBOOK_PATH


if __name__ == "__main__":
    build_notebook()
