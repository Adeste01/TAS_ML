"""
Modul Inferensi, Validasi Masukan, Segmentasi Persona, SHAP Lokal, dan Simulasi What-If
Proyek TAS BD003 – Machine Learning / RPS MR-446 (S2 Sains Data, FSM UKSW)

Modul ini bersifat murni Python (tanpa ketergantungan Streamlit) sehingga dapat:
1. Digunakan langsung oleh aplikasi dashboard multipage Streamlit (Tahap 11).
2. Diuji secara otomatis oleh rangkaian pengujian unit & integrasi MLOps (Tahap 12).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import shap

from preprocessing import (
    BINARY_COLS,
    DomainFeatureEngineer,
    NOMINAL_COLS,
    PROJECT_ROOT,
)


MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

BEST_MODEL_PATH = MODELS_DIR / "best_model_stage09.joblib"
TUNED_LR_PATH = MODELS_DIR / "tuned_lr_stage09.joblib"
KMEANS_BUNDLE_PATH = MODELS_DIR / "kmeans_persona_stage08.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

DEFAULT_EARLY_WARNING_THRESHOLD = 0.24
DEFAULT_STANDARD_THRESHOLD = 0.50

# Nilai baku realistis berbasis median/modus partisi latih (Train Set, n=3.096) UCI ID 697
TRAIN_DEFAULT_RECORD: Dict[str, Any] = {
    "Marital status": 1,
    "Application mode": 1,
    "Application order": 1,
    "Course": 9500,
    "Daytime/evening attendance": 1,
    "Previous qualification": 1,
    "Previous qualification (grade)": 133.1,
    "Nacionality": 1,
    "Mother's qualification": 1,
    "Father's qualification": 37,
    "Mother's occupation": 9,
    "Father's occupation": 9,
    "Admission grade": 126.0,
    "Displaced": 1,
    "Educational special needs": 0,
    "Debtor": 0,
    "Tuition fees up to date": 1,
    "Gender": 0,
    "Scholarship holder": 0,
    "Age at enrollment": 20,
    "International": 0,
    "Curricular units 1st sem (credited)": 0,
    "Curricular units 1st sem (enrolled)": 6,
    "Curricular units 1st sem (evaluations)": 8,
    "Curricular units 1st sem (approved)": 5,
    "Curricular units 1st sem (grade)": 12.33,
    "Curricular units 1st sem (without evaluations)": 0,
    "Curricular units 2nd sem (credited)": 0,
    "Curricular units 2nd sem (enrolled)": 6,
    "Curricular units 2nd sem (evaluations)": 8,
    "Curricular units 2nd sem (approved)": 5,
    "Curricular units 2nd sem (grade)": 12.2,
    "Curricular units 2nd sem (without evaluations)": 0,
    "Unemployment rate": 11.1,
    "Inflation rate": 1.4,
    "GDP": 0.32,
}

MARITAL_STATUS_OPTIONS: Dict[int, str] = {
    1: "1 — Lajang",
    2: "2 — Menikah",
    3: "3 — Duda / Janda",
    4: "4 — Bercerai",
    5: "5 — Serikat Fakta",
    6: "6 — Berpisah Resmi",
}

COMMON_COURSE_CODES: List[int] = [
    9500, 9147, 9238, 9085, 9773, 9670, 9991, 9254,
    171, 9070, 9003, 8014, 9853, 9119, 9130, 9556, 33,
]

FEATURE_LABEL_ID: Dict[str, str] = {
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
    "Curricular units 2nd sem (credited)": "MK Diakui Sem. 2",
    "Curricular units 2nd sem (without evaluations)": "MK Tanpa Ujian Sem. 2",
    "Curricular units 1st sem (approved)": "MK Lulus Sem. 1",
    "Curricular units 1st sem (grade)": "Nilai Sem. 1",
    "Curricular units 1st sem (evaluations)": "Evaluasi Sem. 1",
    "Curricular units 1st sem (enrolled)": "MK Diambil Sem. 1",
    "Curricular units 1st sem (credited)": "MK Diakui Sem. 1",
    "Curricular units 1st sem (without evaluations)": "MK Tanpa Ujian Sem. 1",
    "Admission grade": "Nilai Seleksi Masuk",
    "Previous qualification (grade)": "Nilai Kualifikasi Sblm.",
    "delta_grade_s2_s1": "Tren Nilai S2-S1 (FE)",
    "delta_approved_s2_s1": "Tren Lulus S2-S1 (FE)",
    "eval_rate_sem1": "Rasio Evaluasi Sem. 1 (FE)",
    "is_mature_student": "Mahasiswa Dewasa >=23th (FE)",
    "zero_approved_sem1": "Nol Lulus Sem. 1 (FE)",
    "zero_approved_sem2": "Nol Lulus Sem. 2 (FE)",
    "Scholarship holder": "Penerima Beasiswa (0/1)",
    "Debtor": "Status Penunggak (0/1)",
    "Gender": "Gender Laki-laki (0/1)",
    "Displaced": "Mahasiswa Perantau (0/1)",
    "Daytime/evening attendance": "Kelas Pagi/Siang (0/1)",
    "Educational special needs": "Kebutuhan Khusus (0/1)",
    "International": "Mahasiswa Internasional (0/1)",
    "Application order": "Urutan Pilihan Prodi",
    "Unemployment rate": "Tingkat Pengangguran (%)",
    "Inflation rate": "Laju Inflasi (%)",
    "GDP": "Pertumbuhan GDP",
}

PERSONA_RECOMMENDATIONS: Dict[str, str] = {
    "C1": (
        "Prioritas konseling finansial & akademik segera: evaluasi skema cicilan/keringanan SPP, "
        "bantuan darurat UKT/beasiswa, serta rencana pemulihan SKS Semester 2 bersama Dosen Wali."
    ),
    "C2": (
        "Intervensi pendampingan akademik intensif sejak awal: audit kehadiran, orientasi adaptasi studi, "
        "tutor sebaya, dan asesmen minat/kesesuaian program studi."
    ),
    "C3": (
        "Pemantauan berkala berbasis fleksibilitas jadwal: mahasiswa dewasa berprestasi namun rentan "
        "konflik pekerjaan/keluarga; tawarkan konsultasi studi dan fleksibilitas bimbingan."
    ),
    "C4": (
        "Pertahankan dukungan akademik reguler: mahasiswa berada pada jalur stabil berisiko rendah; "
        "pantau perubahan mendadak pada status pembayaran atau partisipasi evaluasi."
    ),
}

# Batas domain valid untuk pengujian integritas data masukan
NUMERIC_BOUNDS: Dict[str, Tuple[float, float]] = {
    "Application order": (0, 9),
    "Age at enrollment": (16, 80),
    "Previous qualification (grade)": (0.0, 200.0),
    "Admission grade": (0.0, 200.0),
    "Curricular units 1st sem (credited)": (0, 45),
    "Curricular units 1st sem (enrolled)": (0, 45),
    "Curricular units 1st sem (evaluations)": (0, 60),
    "Curricular units 1st sem (approved)": (0, 45),
    "Curricular units 1st sem (grade)": (0.0, 20.0),
    "Curricular units 1st sem (without evaluations)": (0, 45),
    "Curricular units 2nd sem (credited)": (0, 45),
    "Curricular units 2nd sem (enrolled)": (0, 45),
    "Curricular units 2nd sem (evaluations)": (0, 60),
    "Curricular units 2nd sem (approved)": (0, 45),
    "Curricular units 2nd sem (grade)": (0.0, 20.0),
    "Curricular units 2nd sem (without evaluations)": (0, 45),
    "Unemployment rate": (0.0, 50.0),
    "Inflation rate": (-10.0, 30.0),
    "GDP": (-20.0, 20.0),
}


def clean_feature_label(processed_name: str) -> str:
    """Mengubah nama fitur terproses ColumnTransformer menjadi label akademik Bahasa Indonesia."""
    short = processed_name.split("__", 1)[-1]
    return FEATURE_LABEL_ID.get(short, short)


def get_default_student_record() -> Dict[str, Any]:
    """Mengembalikan salinan profil mahasiswa baku berbasis median/modus data latih."""
    return dict(TRAIN_DEFAULT_RECORD)


def get_preset_profiles() -> Dict[str, Dict[str, Any]]:
    """
    Menyediakan 4 profil uji sintetis realistis (unseen profiles) untuk demonstrasi,
    simulasi Dosen Wali, serta pengujian fungsional Tahap 11–12.
    """
    base = get_default_student_record()

    high_risk = dict(base)
    high_risk.update(
        {
            "Age at enrollment": 25,
            "Gender": 1,
            "Tuition fees up to date": 0,
            "Debtor": 1,
            "Scholarship holder": 0,
            "Admission grade": 116.5,
            "Curricular units 1st sem (enrolled)": 6,
            "Curricular units 1st sem (evaluations)": 7,
            "Curricular units 1st sem (approved)": 2,
            "Curricular units 1st sem (grade)": 10.5,
            "Curricular units 2nd sem (enrolled)": 6,
            "Curricular units 2nd sem (evaluations)": 5,
            "Curricular units 2nd sem (approved)": 1,
            "Curricular units 2nd sem (grade)": 10.0,
        }
    )

    medium_risk = dict(base)
    medium_risk.update(
        {
            "Age at enrollment": 23,
            "Gender": 1,
            "Tuition fees up to date": 1,
            "Debtor": 0,
            "Scholarship holder": 0,
            "Admission grade": 122.0,
            "Curricular units 1st sem (enrolled)": 6,
            "Curricular units 1st sem (evaluations)": 9,
            "Curricular units 1st sem (approved)": 4,
            "Curricular units 1st sem (grade)": 11.8,
            "Curricular units 2nd sem (enrolled)": 6,
            "Curricular units 2nd sem (evaluations)": 8,
            "Curricular units 2nd sem (approved)": 3,
            "Curricular units 2nd sem (grade)": 11.4,
        }
    )

    low_risk = dict(base)
    low_risk.update(
        {
            "Age at enrollment": 19,
            "Gender": 0,
            "Tuition fees up to date": 1,
            "Debtor": 0,
            "Scholarship holder": 1,
            "Admission grade": 146.0,
            "Previous qualification (grade)": 148.0,
            "Curricular units 1st sem (enrolled)": 6,
            "Curricular units 1st sem (evaluations)": 6,
            "Curricular units 1st sem (approved)": 6,
            "Curricular units 1st sem (grade)": 14.3,
            "Curricular units 2nd sem (enrolled)": 6,
            "Curricular units 2nd sem (evaluations)": 6,
            "Curricular units 2nd sem (approved)": 6,
            "Curricular units 2nd sem (grade)": 14.6,
        }
    )

    mature_borderline = dict(base)
    mature_borderline.update(
        {
            "Age at enrollment": 33,
            "Daytime/evening attendance": 0,
            "Marital status": 2,
            "Gender": 1,
            "Tuition fees up to date": 1,
            "Debtor": 0,
            "Scholarship holder": 0,
            "Course": 9991,
            "Admission grade": 124.0,
            "Curricular units 1st sem (enrolled)": 5,
            "Curricular units 1st sem (evaluations)": 7,
            "Curricular units 1st sem (approved)": 4,
            "Curricular units 1st sem (grade)": 12.0,
            "Curricular units 2nd sem (enrolled)": 5,
            "Curricular units 2nd sem (evaluations)": 6,
            "Curricular units 2nd sem (approved)": 4,
            "Curricular units 2nd sem (grade)": 11.8,
        }
    )

    return {
        "Profil 1 — Risiko Tinggi (Tunggakan SPP & Gagal Akademik)": high_risk,
        "Profil 2 — Zona Pantauan (Transisi Menengah)": medium_risk,
        "Profil 3 — Risiko Rendah (Beasiswa & Lulus Penuh)": low_risk,
        "Profil 4 — Mahasiswa Dewasa Kelas Malam (Pantauan Khusus)": mature_borderline,
    }


def _is_valid_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float, np.integer, np.floating)):
        return not (math.isnan(float(value)) or math.isinf(float(value)))
    return False


def validate_student_input(
    record: Mapping[str, Any],
    required_columns: Optional[List[str]] = None,
) -> Tuple[bool, List[str]]:
    """
    Memvalidasi integritas struktural, tipe numerik, batas domain, dan konsistensi logis
    dari 36 fitur masukan mahasiswa sebelum inferensi dilakukan.

    Mengembalikan:
      (is_valid: bool, errors: List[str]) dalam Bahasa Indonesia formal.
    """
    errors: List[str] = []

    if not isinstance(record, Mapping):
        return False, ["Format masukan tidak valid: data mahasiswa harus berupa dictionary/mapping."]

    req_cols = required_columns or list(TRAIN_DEFAULT_RECORD.keys())
    missing_cols = [c for c in req_cols if c not in record]
    if missing_cols:
        preview = ", ".join(missing_cols[:5])
        extra = f" (+{len(missing_cols) - 5} kolom lain)" if len(missing_cols) > 5 else ""
        errors.append(f"Kolom wajib tidak lengkap ({len(missing_cols)} kolom hilang): {preview}{extra}.")
        return False, errors

    # 1. Validasi tipe numerik (menolak None, NaN, Inf, boolean, dan string tak-numerik)
    numeric_vals: Dict[str, float] = {}
    for col in req_cols:
        val = record[col]
        if not _is_valid_number(val):
            errors.append(
                f"Nilai pada fitur '{col}' tidak valid ({val!r}): harus berupa angka berhingga (bukan NaN/Inf/teks)."
            )
            continue
        numeric_vals[col] = float(val)

    if errors:
        return False, errors

    # 2. Validasi kolom biner (harus tepat 0 atau 1)
    for col in BINARY_COLS:
        if col in numeric_vals and numeric_vals[col] not in (0.0, 1.0):
            errors.append(f"Fitur biner '{col}' harus bernilai 0 atau 1 (diterima: {numeric_vals[col]}).")

    # 3. Validasi kode kategorikal nominal (harus bilangan bulat non-negatif)
    for col in NOMINAL_COLS:
        if col in numeric_vals:
            v = numeric_vals[col]
            if v < 0 or not v.is_integer():
                errors.append(
                    f"Kode kategori nominal '{col}' harus bilangan bulat non-negatif (diterima: {v})."
                )

    # 4. Validasi batas domain numerik
    for col, (lo, hi) in NUMERIC_BOUNDS.items():
        if col in numeric_vals:
            v = numeric_vals[col]
            if v < lo or v > hi:
                errors.append(
                    f"Nilai '{col}' ({v}) berada di luar rentang domain yang valid [{lo}, {hi}]."
                )

    # 5. Validasi konsistensi logis lintas fitur akademik
    for sem_label, prefix in [
        ("Semester 1", "Curricular units 1st sem"),
        ("Semester 2", "Curricular units 2nd sem"),
    ]:
        enr = numeric_vals.get(f"{prefix} (enrolled)", 0.0)
        app = numeric_vals.get(f"{prefix} (approved)", 0.0)
        grd = numeric_vals.get(f"{prefix} (grade)", 0.0)

        if app > enr:
            errors.append(
                f"Inkonsistensi logis {sem_label}: jumlah MK lulus ({int(app)}) tidak boleh melebihi jumlah MK diambil ({int(enr)})."
            )
        if app == 0 and grd > 0:
            errors.append(
                f"Inkonsistensi logis {sem_label}: rata-rata nilai ({grd:.2f}) harus 0,0 jika jumlah MK lulus adalah 0."
            )
        if app > 0 and grd == 0:
            errors.append(
                f"Inkonsistensi logis {sem_label}: jika terdapat {int(app)} MK lulus, rata-rata nilai tidak boleh 0,0 (skala kelulusan 10–20)."
            )

    return len(errors) == 0, errors


def classify_risk_zone(
    probability: float,
    early_warning_th: float = DEFAULT_EARLY_WARNING_THRESHOLD,
    high_risk_th: float = DEFAULT_STANDARD_THRESHOLD,
) -> Dict[str, str]:
    """
    Memetakan probabilitas risiko putus studi ke 3 zona operasional terkalibrasi (Tahap 10).
    """
    if probability >= high_risk_th:
        return {
            "zone_code": "MERAH",
            "zone_label": "Zona Merah — Intervensi Prioritas",
            "severity": "error",
            "badge_color": "red",
            "action_summary": (
                "Risiko tinggi terdeteksi. Disarankan pemanggilan konseling akademik & evaluasi finansial "
                "prioritas oleh Dosen Wali/Kaprodi dalam 1–2 minggu."
            ),
        }
    if probability >= early_warning_th:
        return {
            "zone_code": "KUNING",
            "zone_label": "Zona Kuning — Pantauan Menengah",
            "severity": "warning",
            "badge_color": "orange",
            "action_summary": (
                "Berada pada zona peringatan dini/transisi. Disarankan check-in proaktif Dosen Wali, "
                "pemantauan progres SKS, serta penawaran tutor atau klinik belajar."
            ),
        }
    return {
        "zone_code": "HIJAU",
        "zone_label": "Zona Hijau — Risiko Rendah",
        "severity": "success",
        "badge_color": "green",
        "action_summary": (
            "Profil akademik dan finansial relatif stabil. Pertahankan pemantauan reguler, "
            "namun tetap waspadai faktor non-akademik yang tidak tercatat pada sistem (silent dropout)."
        ),
    }


class DropoutPredictor:
    """
    Mesin inferensi produksi yang memuat model tersimpan (Gradient Boosting Tuned,
    Logistic Regression Tuned, dan K-Means Persona K=4) beserta penjelas SHAP lokal.
    """

    def __init__(
        self,
        best_model_path: Path = BEST_MODEL_PATH,
        tuned_lr_path: Path = TUNED_LR_PATH,
        kmeans_path: Path = KMEANS_BUNDLE_PATH,
        metadata_path: Path = METADATA_PATH,
    ) -> None:
        self.best_model = joblib.load(best_model_path)
        self.lr_model = joblib.load(tuned_lr_path)
        self.kmeans_bundle = joblib.load(kmeans_path)
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.input_columns: List[str] = list(self.metadata["input_columns"])
        self.early_warning_threshold: float = float(
            self.metadata.get("early_warning_threshold_val", DEFAULT_EARLY_WARNING_THRESHOLD)
        )

        # Pra-inisialisasi TreeSHAP untuk Gradient Boosting agar inferensi lokal sangat cepat
        gb_prep = self.best_model.named_steps["preprocessor"]
        gb_clf = self.best_model.named_steps["classifier"]
        self.gb_explainer = shap.TreeExplainer(gb_clf)
        self.gb_base_value = float(np.atleast_1d(self.gb_explainer.expected_value)[-1])
        self.gb_feature_names = list(
            gb_prep.named_steps["column_transform"].get_feature_names_out()
        )

        lr_prep = self.lr_model.named_steps["preprocessor"]
        self.lr_feature_names = list(
            lr_prep.named_steps["column_transform"].get_feature_names_out()
        )
        self._fe_helper = DomainFeatureEngineer(enabled=True)

    def _to_dataframe(self, record: Mapping[str, Any]) -> pd.DataFrame:
        ordered = {col: record[col] for col in self.input_columns}
        return pd.DataFrame([ordered])

    def assign_persona(self, df_one: pd.DataFrame) -> Dict[str, Any]:
        """Menentukan klaster persona K-Means (C1–C4) secara bebas leakage menggunakan scaler latih."""
        df_fe = self._fe_helper.transform(df_one)
        profile_features = self.kmeans_bundle["profile_features"]
        x_prof = df_fe[profile_features].values.astype(np.float64)
        x_scaled = self.kmeans_bundle["scaler"].transform(x_prof)
        raw_cluster = int(self.kmeans_bundle["kmeans"].predict(x_scaled)[0])
        mapped_id = int(self.kmeans_bundle["cluster_remap"][raw_cluster])
        cluster_code = f"C{mapped_id + 1}"
        persona_name = str(self.kmeans_bundle["persona_names"][mapped_id])
        return {
            "cluster_id": mapped_id,
            "cluster_code": cluster_code,
            "persona_name": persona_name,
            "recommendation": PERSONA_RECOMMENDATIONS.get(cluster_code, ""),
            "engineered_summary": {
                "financial_risk_score": float(df_fe["financial_risk_score"].iloc[0]),
                "pass_rate_sem1": float(df_fe["pass_rate_sem1"].iloc[0]),
                "pass_rate_sem2": float(df_fe["pass_rate_sem2"].iloc[0]),
                "failed_units_sem1": float(df_fe["failed_units_sem1"].iloc[0]),
                "failed_units_sem2": float(df_fe["failed_units_sem2"].iloc[0]),
                "delta_grade_s2_s1": float(df_fe["delta_grade_s2_s1"].iloc[0]),
                "delta_approved_s2_s1": float(df_fe["delta_approved_s2_s1"].iloc[0]),
            },
        }

    def explain_local(
        self,
        df_one: pd.DataFrame,
        model_key: str = "gb",
        top_k: int = 8,
    ) -> Dict[str, Any]:
        """Menghitung atribusi kontribusi fitur lokal dalam skala log-odds."""
        if model_key == "gb":
            prep = self.best_model.named_steps["preprocessor"]
            x_proc = prep.transform(df_one)
            sv = self.gb_explainer.shap_values(x_proc)
            if isinstance(sv, list):
                sv_row = np.asarray(sv[1]).ravel()
            elif np.ndim(sv) == 3:
                sv_row = np.asarray(sv[0, :, 1]).ravel()
            else:
                sv_row = np.asarray(sv[0]).ravel()
            fnames = self.gb_feature_names
            base_value = self.gb_base_value
            method_name = "TreeSHAP Eksak (log-odds)"
        elif model_key == "lr":
            prep = self.lr_model.named_steps["preprocessor"]
            clf = self.lr_model.named_steps["classifier"]
            x_proc = prep.transform(df_one)
            coefs = clf.coef_.ravel()
            sv_row = (x_proc[0] * coefs).astype(np.float64)
            fnames = self.lr_feature_names
            base_value = float(clf.intercept_[0])
            method_name = "Kontribusi Linear Eksak w_j * x_j (log-odds)"
        else:
            raise ValueError(f"model_key tidak dikenal: {model_key!r}. Gunakan 'gb' atau 'lr'.")

        order = np.argsort(np.abs(sv_row))[::-1][:top_k]
        contributions = []
        for idx in order:
            val = float(sv_row[idx])
            raw_fname = fnames[idx]
            contributions.append(
                {
                    "fitur_terproses": raw_fname,
                    "fitur_asli": raw_fname.split("__", 1)[-1],
                    "label_id": clean_feature_label(raw_fname),
                    "kontribusi_log_odds": round(val, 4),
                    "arah": "Menaikkan Risiko (+)" if val >= 0 else "Menurunkan Risiko (-)",
                }
            )

        return {
            "method": method_name,
            "base_value_log_odds": round(base_value, 4),
            "predicted_log_odds": round(float(base_value + np.sum(sv_row)), 4),
            "top_contributions": contributions,
        }

    def predict_single(
        self,
        record: Mapping[str, Any],
        threshold: Optional[float] = None,
        model_key: str = "gb",
        top_k_shap: int = 8,
    ) -> Dict[str, Any]:
        """
        Menjalankan validasi, prediksi probabilitas putus studi, klasifikasi zona risiko,
        segmentasi persona K-Means, serta penjelasan lokal SHAP untuk satu mahasiswa.
        """
        is_valid, errors = validate_student_input(record, required_columns=self.input_columns)
        if not is_valid:
            raise ValueError("Validasi masukan gagal:\n- " + "\n- ".join(errors))

        th = self.early_warning_threshold if threshold is None else float(threshold)
        if not (0.01 <= th <= 0.99):
            raise ValueError(f"Ambang keputusan harus berada pada rentang [0,01; 0,99] (diterima: {th}).")

        t0 = time.perf_counter()
        df_one = self._to_dataframe(record)

        if model_key == "gb":
            model = self.best_model
            model_label = "Gradient Boosting (Tuned — Model Utama)"
        elif model_key == "lr":
            model = self.lr_model
            model_label = "Logistic Regression ElasticNet (Tuned — Pembanding)"
        else:
            raise ValueError(f"model_key tidak dikenal: {model_key!r}. Gunakan 'gb' atau 'lr'.")

        prob_dropout = float(model.predict_proba(df_one)[0, 1])
        pred_class = int(prob_dropout >= th)
        pred_label = "Berisiko Putus Studi (Perlu Peringatan Dini)" if pred_class == 1 else "Non-Dropout (Stabil)"

        risk_zone = classify_risk_zone(
            prob_dropout,
            early_warning_th=min(th, DEFAULT_STANDARD_THRESHOLD),
            high_risk_th=max(th, DEFAULT_STANDARD_THRESHOLD),
        )
        persona = self.assign_persona(df_one)
        explanation = self.explain_local(df_one, model_key=model_key, top_k=top_k_shap)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "model_key": model_key,
            "model_label": model_label,
            "threshold_used": round(th, 2),
            "probability_dropout": round(prob_dropout, 4),
            "probability_pct": round(prob_dropout * 100.0, 2),
            "predicted_class": pred_class,
            "predicted_label": pred_label,
            "risk_zone": risk_zone,
            "persona": persona,
            "explanation": explanation,
            "latency_ms": elapsed_ms,
        }

    def simulate_what_if(
        self,
        base_record: Mapping[str, Any],
        overrides: Mapping[str, Any],
        threshold: Optional[float] = None,
        model_key: str = "gb",
    ) -> Dict[str, Any]:
        """
        Simulasi 'What-If' berbasis asosiasi prediktif untuk mengevaluasi perubahan skor
        risiko apabila faktor yang dapat ditindaklanjuti (SPP, beasiswa, MK lulus, nilai)
        berubah. Dilengkapi penafian non-kausal yang eksplisit.
        """
        before = self.predict_single(base_record, threshold=threshold, model_key=model_key)

        modified_record = dict(base_record)
        modified_record.update(overrides)

        # Jaga konsistensi nilai jika simulasi mengubah approved dari 0 ke >0 atau sebaliknya
        for prefix in ("Curricular units 1st sem", "Curricular units 2nd sem"):
            app_col = f"{prefix} (approved)"
            grd_col = f"{prefix} (grade)"
            enr_col = f"{prefix} (enrolled)"
            if modified_record[app_col] > modified_record[enr_col]:
                modified_record[enr_col] = modified_record[app_col]
            if modified_record[app_col] == 0:
                modified_record[grd_col] = 0.0
            elif modified_record[app_col] > 0 and modified_record[grd_col] == 0.0:
                modified_record[grd_col] = 11.5

        after = self.predict_single(modified_record, threshold=threshold, model_key=model_key)
        delta_prob = round(after["probability_dropout"] - before["probability_dropout"], 4)

        return {
            "before": before,
            "after": after,
            "modified_record": modified_record,
            "delta_probability": delta_prob,
            "delta_pct_points": round(delta_prob * 100.0, 2),
            "disclaimer": (
                "Catatan Ilmiah (Non-Kausal): Simulasi 'What-If' ini menunjukkan perubahan prediksi "
                "berdasarkan pola korelasional historis pada model, bukan jaminan efek kausal intervensi. "
                "Keputusan akhir tetap berada pada pertimbangan profesional Dosen Wali dan Kaprodi."
            ),
        }
