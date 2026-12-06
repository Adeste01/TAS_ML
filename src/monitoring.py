"""
Modul Pemantauan Kesehatan Model & Deteksi Data Drift (Basic MLOps — Tahap 12)
Proyek TAS BD003 – Machine Learning / RPS MR-446 (S2 Sains Data, FSM UKSW)

Menyediakan mekanisme pemantauan operasional berbasis:
1. Population Stability Index (PSI) untuk fitur numerik, biner, dan distribusi skor probabilitas.
2. Uji Kolmogorov-Smirnov (KS two-sample) untuk pergeseran distribusi fitur numerik.
3. Audit kesehatan kalibrasi (Brier Score & Expected Calibration Error / ECE) saat label aktual tersedia.
4. Verifikasi integritas checksum SHA-256 seluruh artefak model tersimpan.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import brier_score_loss

from preprocessing import DomainFeatureEngineer, PROJECT_ROOT


MODELS_DIR = PROJECT_ROOT / "models"

MONITORED_NUMERIC_FEATURES: List[str] = [
    "failed_units_sem2",
    "pass_rate_sem2",
    "failed_units_sem1",
    "pass_rate_sem1",
    "financial_risk_score",
    "Age at enrollment",
    "Curricular units 2nd sem (grade)",
    "Admission grade",
]

MONITORED_BINARY_FEATURES: List[str] = [
    "Tuition fees up to date",
    "Debtor",
    "Scholarship holder",
]


def compute_file_sha256(path: Path) -> str:
    """Menghitung hash SHA-256 heksadesimal huruf besar untuk verifikasi integritas artefak."""
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def compute_numeric_psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """
    Menghitung Population Stability Index (PSI) pada variabel numerik dengan batas bin kuantil
    yang dipelajari hanya dari distribusi referensi.
    """
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = np.clip(ref_counts / max(len(ref), 1), eps, 1.0)
    cur_pct = np.clip(cur_counts / max(len(cur), 1), eps, 1.0)
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(max(psi, 0.0), 5)


def compute_categorical_psi(
    reference: np.ndarray,
    current: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Menghitung PSI untuk fitur diskrit/biner berdasarkan proporsi tiap kategori."""
    ref = pd.Series(reference).astype(str)
    cur = pd.Series(current).astype(str)
    categories = sorted(set(ref.unique()).union(set(cur.unique())))

    ref_dist = ref.value_counts(normalize=True)
    cur_dist = cur.value_counts(normalize=True)

    psi = 0.0
    for cat in categories:
        r = max(float(ref_dist.get(cat, 0.0)), eps)
        c = max(float(cur_dist.get(cat, 0.0)), eps)
        psi += (c - r) * np.log(c / r)
    return round(max(float(psi), 0.0), 5)


def classify_psi_status(psi_value: float) -> str:
    """Klasifikasi ambang baku PSI untuk peringatan drift MLOps."""
    if psi_value >= 0.20:
        return "ALERT_DRIFT_SIGNIFIKAN"
    if psi_value >= 0.10:
        return "PERINGATAN_DRIFT_RINGAN"
    return "STABIL"


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Menghitung Expected Calibration Error (ECE) berbasis 10 bin seragam."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_t)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_p >= lo) & (y_p <= hi) if i == n_bins - 1 else (y_p >= lo) & (y_p < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_t[mask])) - float(np.mean(y_p[mask])))
    return round(float(ece), 5)


def evaluate_calibration_health(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    """Menilai kesehatan kalibrasi model ketika label aktual pasca-semester telah terkumpul."""
    brier = round(float(brier_score_loss(y_true, y_prob)), 5)
    ece = compute_ece(y_true, y_prob)
    if ece > 0.08 or brier > 0.14:
        status = "KRITIS_RETRAINING"
    elif ece > 0.05 or brier > 0.11:
        status = "PERLU_KALIBRASI_ULANG"
    else:
        status = "SEHAT"
    return {
        "brier_score": brier,
        "ece": ece,
        "status": status,
    }


def evaluate_cohort_drift(
    X_ref_raw: pd.DataFrame,
    X_cur_raw: pd.DataFrame,
    prob_ref: Optional[np.ndarray] = None,
    prob_cur: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Menjalankan audit data drift menyeluruh antara kohort referensi (mis. Train Set)
    dan kohort baru/masuk pada fitur-fitur paling berpengaruh serta distribusi skor prediksi.
    """
    fe = DomainFeatureEngineer(enabled=True)
    df_ref = fe.transform(X_ref_raw)
    df_cur = fe.transform(X_cur_raw)

    feature_reports: List[Dict[str, Any]] = []
    max_psi = 0.0
    alert_features: List[str] = []
    warn_features: List[str] = []

    for col in MONITORED_NUMERIC_FEATURES:
        psi = compute_numeric_psi(df_ref[col].values, df_cur[col].values)
        ks_stat, ks_p = ks_2samp(df_ref[col].values, df_cur[col].values)
        status = classify_psi_status(psi)
        max_psi = max(max_psi, psi)
        if status == "ALERT_DRIFT_SIGNIFIKAN":
            alert_features.append(col)
        elif status == "PERINGATAN_DRIFT_RINGAN":
            warn_features.append(col)
        feature_reports.append(
            {
                "fitur": col,
                "tipe": "numerik",
                "psi": psi,
                "ks_stat": round(float(ks_stat), 5),
                "ks_pvalue": round(float(ks_p), 5),
                "ref_mean": round(float(df_ref[col].mean()), 4),
                "cur_mean": round(float(df_cur[col].mean()), 4),
                "status": status,
            }
        )

    for col in MONITORED_BINARY_FEATURES:
        psi = compute_categorical_psi(df_ref[col].values, df_cur[col].values)
        status = classify_psi_status(psi)
        max_psi = max(max_psi, psi)
        if status == "ALERT_DRIFT_SIGNIFIKAN":
            alert_features.append(col)
        elif status == "PERINGATAN_DRIFT_RINGAN":
            warn_features.append(col)
        feature_reports.append(
            {
                "fitur": col,
                "tipe": "biner",
                "psi": psi,
                "ks_stat": None,
                "ks_pvalue": None,
                "ref_mean": round(float(df_ref[col].mean()), 4),
                "cur_mean": round(float(df_cur[col].mean()), 4),
                "status": status,
            }
        )

    prediction_drift: Optional[Dict[str, Any]] = None
    if prob_ref is not None and prob_cur is not None:
        prob_psi = compute_numeric_psi(prob_ref, prob_cur)
        prob_ks, prob_p = ks_2samp(prob_ref, prob_cur)
        prob_status = classify_psi_status(prob_psi)
        max_psi = max(max_psi, prob_psi)
        if prob_status == "ALERT_DRIFT_SIGNIFIKAN":
            alert_features.append("predicted_probability")
        elif prob_status == "PERINGATAN_DRIFT_RINGAN":
            warn_features.append("predicted_probability")
        prediction_drift = {
            "psi": prob_psi,
            "ks_stat": round(float(prob_ks), 5),
            "ks_pvalue": round(float(prob_p), 5),
            "ref_mean_prob": round(float(np.mean(prob_ref)), 4),
            "cur_mean_prob": round(float(np.mean(prob_cur)), 4),
            "ref_flagged_t024_pct": round(float(np.mean(prob_ref >= 0.24) * 100), 2),
            "cur_flagged_t024_pct": round(float(np.mean(prob_cur >= 0.24) * 100), 2),
            "status": prob_status,
        }

    overall_status = (
        "ALERT_DRIFT_SIGNIFIKAN"
        if alert_features
        else ("PERINGATAN_DRIFT_RINGAN" if warn_features else "STABIL")
    )

    return {
        "n_reference": int(len(X_ref_raw)),
        "n_current": int(len(X_cur_raw)),
        "overall_status": overall_status,
        "max_psi": round(max_psi, 5),
        "alert_features": alert_features,
        "warning_features": warn_features,
        "prediction_drift": prediction_drift,
        "feature_reports": feature_reports,
    }


def build_model_registry_manifest(models_dir: Path = MODELS_DIR) -> List[Dict[str, Any]]:
    """Menyusun inventaris integritas (ukuran & SHA-256) seluruh artefak di direktori models/."""
    manifest = []
    for fpath in sorted(models_dir.iterdir()):
        if fpath.is_file() and fpath.suffix in (".joblib", ".json"):
            manifest.append(
                {
                    "filename": fpath.name,
                    "bytes": int(fpath.stat().st_size),
                    "sha256": compute_file_sha256(fpath),
                }
            )
    return manifest


def save_drift_baseline(
    baseline_payload: Mapping[str, Any],
    output_path: Path = MODELS_DIR / "drift_baseline_stage12.json",
) -> Path:
    """Menyimpan artefak baseline drift & registry SHA-256 ke direktori models/."""
    output_path.write_text(json.dumps(dict(baseline_payload), indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path
