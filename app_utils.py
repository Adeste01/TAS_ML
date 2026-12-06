"""
Utilitas Pemuatan Data, Artefak Eksperimen, dan Model Ter-cache untuk Dashboard Streamlit
Proyek TAS BD003 – Machine Learning / RPS MR-446 (S2 Sains Data, FSM UKSW)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from inference import DropoutPredictor  # noqa: E402
from preprocessing import load_raw_dataset  # noqa: E402


DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"


@st.cache_resource(show_spinner="Memuat model teroptimasi dan penjelas TreeSHAP...")
def get_predictor() -> DropoutPredictor:
    """Memuat model tersimpan (GB Tuned, LR Tuned, K-Means K=4, TreeSHAP) sekali per sesi server."""
    return DropoutPredictor()


@st.cache_data(ttl=3600, show_spinner=False)
def load_dataset_bundle() -> Tuple[pd.DataFrame, Dict[str, list]]:
    """Memuat data mentah read-only beserta label target & partisi stratifikasi 70/15/15."""
    X, y_bin, y_3c = load_raw_dataset()
    splits = json.loads((DATA_PROCESSED_DIR / "split_indices.json").read_text(encoding="utf-8"))

    partisi = pd.Series("Unknown", index=X.index, dtype="object")
    partisi.iloc[splits["train"]] = "Train (70%)"
    partisi.iloc[splits["val"]] = "Validation (15%)"
    partisi.iloc[splits["test"]] = "Test (15%)"

    df = X.copy()
    df["Target_3Kelas"] = y_3c.values
    df["Target_Dropout"] = y_bin.values
    df["Partisi"] = partisi.values
    return df, splits


@st.cache_data(ttl=3600, show_spinner=False)
def load_data_dictionary() -> pd.DataFrame:
    """Memuat kamus data 37 kolom UCI ID 697."""
    return pd.read_csv(DATA_PROCESSED_DIR / "data_dictionary.csv", encoding="utf-8-sig")


@st.cache_data(ttl=3600, show_spinner=False)
def load_csv_output(filename: str) -> pd.DataFrame:
    """Memuat berkas tabel hasil eksperimen (CSV) dari folder outputs/."""
    return pd.read_csv(OUTPUT_DIR / filename, encoding="utf-8-sig")


@st.cache_data(ttl=3600, show_spinner=False)
def load_json_output(filename: str) -> Dict[str, Any]:
    """Memuat ringkasan hasil eksperimen terverifikasi (JSON) dari folder outputs/."""
    return json.loads((OUTPUT_DIR / filename).read_text(encoding="utf-8"))


def get_figure_path(filename: str) -> Path:
    """Mengembalikan path absolut berkas visualisasi ilmiah di outputs/figures/."""
    return FIGURES_DIR / filename
