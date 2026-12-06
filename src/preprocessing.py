"""
Modul Prapemrosesan dan Rekayasa Fitur Bebas Kebocoran Data (Reusable Pipeline)
Proyek TAS BD003 – Machine Learning / RPS MR-446 (S2 Sains Data, FSM UKSW)

Modul ini menjadi sumber kebenaran tunggal (single source of truth) untuk:
1. Pemuatan data mentah UCI ID 697 secara read-only.
2. Pemetaan kolom ke blok temporal (T0: Pra-Kuliah, T1: Sem. 1, T2: Sem. 2).
3. Pembagian data Stratified 70% Train / 15% Validation / 15% Test berdasarkan 3 kelas asli.
4. Rekayasa fitur berbasis domain pendidikan tinggi (deterministik per baris, 0 leakage).
5. Pembangunan scikit-learn ColumnTransformer/Pipeline bebas data leakage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_CSV_PATH = PROJECT_ROOT / "data" / "raw" / "data.csv"

# Kelompok fitur asli berdasarkan audit semantik Tahap 3 & EDA Tahap 4
NOMINAL_COLS: List[str] = [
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

BINARY_COLS: List[str] = [
    "Daytime/evening attendance",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International",
]

SKEWED_COUNT_COLS: List[str] = [
    "Application order",
    "Age at enrollment",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (without evaluations)",
]

REGULAR_NUM_COLS: List[str] = [
    "Previous qualification (grade)",
    "Admission grade",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
]

# Definisi blok fitur temporal untuk Early-Stage Ablation Study (Tahap 9)
T0_PRE_ENROLLMENT_COLS: List[str] = [
    "Marital status",
    "Application mode",
    "Application order",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Previous qualification (grade)",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Admission grade",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "Age at enrollment",
    "International",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
]

T1_SEM1_ADDED_COLS: List[str] = [
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
]

T2_SEM2_ADDED_COLS: List[str] = [
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
]

ENGINEERED_T0_COLS = ["financial_risk_score", "grade_admission_diff", "is_mature_student"]
ENGINEERED_T1_COLS = ["pass_rate_sem1", "eval_rate_sem1", "zero_approved_sem1", "failed_units_sem1"]
ENGINEERED_T2_COLS = [
    "pass_rate_sem2",
    "zero_approved_sem2",
    "failed_units_sem2",
    "delta_approved_s2_s1",
    "delta_grade_s2_s1",
]
ALL_ENGINEERED_COLS = ENGINEERED_T0_COLS + ENGINEERED_T1_COLS + ENGINEERED_T2_COLS


def load_raw_dataset(csv_path: Path = RAW_CSV_PATH) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Membaca data mentah secara aman tanpa mengubah berkas asli.
    Mengembalikan:
      - X: DataFrame 36 fitur prediktor (nama kolom telah dibersihkan dari tab/spasi)
      - y_binary: Series target biner (1 = Dropout, 0 = Non-Dropout [Graduate + Enrolled])
      - y_3class: Series target 3 kelas asli (Graduate, Dropout, Enrolled)
    """
    df = pd.read_csv(csv_path, sep=";", encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    y_3class = df["Target"].astype(str).copy()
    y_binary = (y_3class == "Dropout").astype(int)
    y_binary.name = "target_dropout"
    X = df.drop(columns=["Target"]).copy()
    return X, y_binary, y_3class


def create_stratified_splits(
    X: pd.DataFrame,
    y_binary: pd.Series,
    y_3class: pd.Series,
    random_state: int = RANDOM_STATE,
) -> Dict[str, np.ndarray]:
    """
    Membagi data menjadi 70% Train / 15% Validation / 15% Test secara terstratifikasi
    pada 3 kelas asli (Graduate, Dropout, Enrolled) agar proporsi target biner maupun
    sub-kelompok Enrolled terjaga konsisten di ketiga partisi.
    """
    all_idx = np.arange(len(X))
    train_idx, temp_idx = train_test_split(
        all_idx,
        test_size=0.30,
        stratify=y_3class,
        random_state=random_state,
    )
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        stratify=y_3class.iloc[temp_idx],
        random_state=random_state,
    )
    return {
        "train": np.sort(train_idx),
        "val": np.sort(val_idx),
        "test": np.sort(test_idx),
    }


def _safe_log1p(arr: np.ndarray) -> np.ndarray:
    """Transformasi log1p aman (memastikan nilai tidak negatif sebelum log1p)."""
    return np.log1p(np.clip(arr, a_min=0.0, a_max=None))


def _cast_to_str(arr: np.ndarray) -> np.ndarray:
    """
    Konversi kode kategori (int maupun float hasil imputasi NaN seperti 9254.0)
    ke representasi string kanonik ('9254') agar konsisten pada OneHotEncoder.
    """
    arr_obj = np.asarray(arr, dtype=object)
    flat = []
    for v in arr_obj.ravel():
        if v is None or (isinstance(v, float) and np.isnan(v)):
            flat.append("MISSING")
        elif isinstance(v, (int, np.integer)):
            flat.append(str(int(v)))
        elif isinstance(v, (float, np.floating)) and float(v).is_integer():
            flat.append(str(int(v)))
        else:
            s = str(v).strip()
            flat.append(s[:-2] if s.endswith(".0") else s)
    return np.array(flat, dtype=object).reshape(arr_obj.shape)


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Transformer rekayasa fitur berbasis domain pendidikan tinggi (row-wise deterministic).
    Seluruh fitur dibentuk hanya dari nilai pada baris mahasiswa itu sendiri (0 data leakage)
    dan adaptif terhadap blok temporal (T0, T1, T2) untuk mendukung Early-Stage Ablation Study.
    """

    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def fit(self, X: pd.DataFrame, y=None):
        self.input_columns_ = list(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        if not self.enabled:
            return df

        cols = set(df.columns)

        # Blok T0 — Pra-Kuliah
        if {"Tuition fees up to date", "Debtor", "Scholarship holder"}.issubset(cols):
            df["financial_risk_score"] = (
                (1.0 - df["Tuition fees up to date"].astype(float))
                + df["Debtor"].astype(float)
                + (1.0 - df["Scholarship holder"].astype(float))
            )
        if {"Admission grade", "Previous qualification (grade)"}.issubset(cols):
            df["grade_admission_diff"] = (
                df["Admission grade"].astype(float)
                - df["Previous qualification (grade)"].astype(float)
            )
        if "Age at enrollment" in cols:
            df["is_mature_student"] = (df["Age at enrollment"].astype(float) >= 23.0).astype(int)

        # Blok T1 — Performa Semester 1
        s1_req = {
            "Curricular units 1st sem (enrolled)",
            "Curricular units 1st sem (approved)",
            "Curricular units 1st sem (evaluations)",
        }
        if s1_req.issubset(cols):
            enr1 = df["Curricular units 1st sem (enrolled)"].astype(float)
            app1 = df["Curricular units 1st sem (approved)"].astype(float)
            ev1 = df["Curricular units 1st sem (evaluations)"].astype(float)
            df["pass_rate_sem1"] = np.where(enr1 > 0, np.clip(app1 / enr1, 0.0, 1.5), 0.0)
            df["eval_rate_sem1"] = np.where(ev1 > 0, np.clip(app1 / ev1, 0.0, 1.5), 0.0)
            df["zero_approved_sem1"] = (app1 == 0).astype(int)
            df["failed_units_sem1"] = np.maximum(enr1 - app1, 0.0)

        # Blok T2 — Performa Semester 2 & Tren Antar-Semester
        s2_req = {
            "Curricular units 2nd sem (enrolled)",
            "Curricular units 2nd sem (approved)",
            "Curricular units 2nd sem (grade)",
        }
        if s2_req.issubset(cols):
            enr2 = df["Curricular units 2nd sem (enrolled)"].astype(float)
            app2 = df["Curricular units 2nd sem (approved)"].astype(float)
            grd2 = df["Curricular units 2nd sem (grade)"].astype(float)
            df["pass_rate_sem2"] = np.where(enr2 > 0, np.clip(app2 / enr2, 0.0, 1.5), 0.0)
            df["zero_approved_sem2"] = (app2 == 0).astype(int)
            df["failed_units_sem2"] = np.maximum(enr2 - app2, 0.0)
            if "Curricular units 1st sem (approved)" in cols:
                df["delta_approved_s2_s1"] = app2 - df["Curricular units 1st sem (approved)"].astype(float)
            if "Curricular units 1st sem (grade)" in cols:
                df["delta_grade_s2_s1"] = grd2 - df["Curricular units 1st sem (grade)"].astype(float)

        return df


def build_preprocessor(
    input_columns: List[str],
    use_feature_engineering: bool = True,
    encode_nominal: bool = True,
    min_frequency: int = 20,
    scale_numeric: bool = True,
) -> Pipeline:
    """
    Membangun scikit-learn Pipeline prapemrosesan penuh yang bebas data leakage.
    Seluruh parameter statistik (median/modus imputasi, kategori OneHotEncoder,
    mean/std StandardScaler) dipelajari HANYA saat .fit() pada data latih.
    """
    # Simulasikan nama kolom pasca rekayasa fitur tanpa menyentuh nilai data
    dummy_df = pd.DataFrame({c: [0.0] for c in input_columns})
    fe = DomainFeatureEngineer(enabled=use_feature_engineering)
    out_cols = list(fe.fit_transform(dummy_df).columns)

    nom_cols = [c for c in NOMINAL_COLS if c in out_cols]
    bin_cols = [
        c
        for c in (BINARY_COLS + ["is_mature_student", "zero_approved_sem1", "zero_approved_sem2"])
        if c in out_cols
    ]
    skew_cols = [
        c
        for c in (SKEWED_COUNT_COLS + ["failed_units_sem1", "failed_units_sem2"])
        if c in out_cols
    ]
    reg_num_cols = [c for c in out_cols if c not in nom_cols and c not in bin_cols and c not in skew_cols]

    transformers = []

    if skew_cols:
        steps_skew = [
            ("imputer", SimpleImputer(strategy="median")),
            ("log1p", FunctionTransformer(_safe_log1p, feature_names_out="one-to-one")),
        ]
        if scale_numeric:
            steps_skew.append(("scaler", StandardScaler()))
        transformers.append(("num_skew", Pipeline(steps_skew), skew_cols))

    if reg_num_cols:
        steps_num = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            steps_num.append(("scaler", StandardScaler()))
        transformers.append(("num_reg", Pipeline(steps_num), reg_num_cols))

    if bin_cols:
        transformers.append(
            ("bin", Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))]), bin_cols)
        )

    if nom_cols:
        if encode_nominal:
            nom_pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("to_str", FunctionTransformer(_cast_to_str, feature_names_out="one-to-one")),
                    (
                        "ohe",
                        OneHotEncoder(
                            min_frequency=min_frequency,
                            handle_unknown="infrequent_if_exist",
                            sparse_output=False,
                        ),
                    ),
                ]
            )
            transformers.append(("nom_ohe", nom_pipe, nom_cols))
        else:
            # Mode pembanding diagnostik: nominal dibiarkan sebagai numerik mentah (untuk mengukur dampak OHE)
            steps_raw_nom = [("imputer", SimpleImputer(strategy="median"))]
            if scale_numeric:
                steps_raw_nom.append(("scaler", StandardScaler()))
            transformers.append(("nom_raw", Pipeline(steps_raw_nom), nom_cols))

    ct = ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=True)

    return Pipeline(
        [
            ("feature_engineering", DomainFeatureEngineer(enabled=use_feature_engineering)),
            ("column_transform", ct),
        ]
    )
