"""
Audit Akhir Otomatis 9 Luaran Wajib TAS, Konsistensi Angka Lintas Tahap, & Kesiapan 25 Indikator CPMK
Proyek TAS BD003 – Machine Learning / RPS MR-446 (S2 Sains Data, FSM UKSW)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "stage14_final_audit.json"


def file_info(rel_path: str) -> Dict[str, Any]:
    p = PROJECT_ROOT / rel_path
    exists = p.exists()
    return {
        "path": rel_path,
        "exists": exists,
        "bytes": int(p.stat().st_size) if exists and p.is_file() else 0,
    }


def run_final_audit() -> Dict[str, Any]:
    # 1. Audit 9 Luaran Wajib Resmi TAS (PDF Halaman 9)
    deliverables = {
        "L1_Artikel_Ilmiah": [
            file_info("docs/Artikel_Ilmiah_TAS_DropoutML.md"),
            file_info("docs/Artikel_Ilmiah_TAS_DropoutML.pdf"),
        ],
        "L2_Executable_Notebook": [file_info("notebooks/TAS_DropoutML_EndToEnd.ipynb")],
        "L3_Dataset_dan_Kamus_Data": [
            file_info("data/raw/uci_697_raw.zip"),
            file_info("data/raw/data.csv"),
            file_info("data/processed/data_dictionary.csv"),
            file_info("data/processed/split_indices.json"),
            file_info("data/processed/train_processed.csv"),
            file_info("data/processed/val_processed.csv"),
            file_info("data/processed/test_processed.csv"),
        ],
        "L4_Dokumentasi_Eksperimen": [
            file_info("outputs/figures/fig01_diagram_metodologi.png"),
            *[
                file_info(f"docs/dokumentasi_eksperimen/{name}")
                for name in [
                    "Tahap_01_Formulasi_Masalah.md",
                    "Tahap_02_Kajian_Pustaka.md",
                    "Tahap_03_Akuisisi_dan_Pemahaman_Data.md",
                    "Tahap_04_Exploratory_Data_Analysis.md",
                    "Tahap_05_Preprocessing_dan_Feature_Engineering.md",
                    "Tahap_06_Landasan_Matematis_dan_NumPy.md",
                    "Tahap_07_Eksperimen_Supervised_Learning.md",
                    "Tahap_08_Unsupervised_dan_Reduksi_Dimensi.md",
                    "Tahap_09_Evaluasi_dan_Optimasi_Model.md",
                    "Tahap_10_Interpretabilitas_Model_SHAP.md",
                    "Tahap_11_Aplikasi_Dashboard_Streamlit.md",
                    "Tahap_12_MLOps_Dasar_dan_Pengujian.md",
                    "Tahap_13_Pertanggungjawaban_Ilmiah_dan_Notebook.md",
                ]
            ],
        ],
        "L5_Aplikasi_Dashboard_7_Menu": [
            file_info("streamlit_app.py"),
            file_info("app_utils.py"),
            file_info(".streamlit/config.toml"),
            file_info("app_pages/01_home.py"),
            file_info("app_pages/02_dataset.py"),
            file_info("app_pages/03_exploration.py"),
            file_info("app_pages/04_modelling.py"),
            file_info("app_pages/05_evaluation.py"),
            file_info("app_pages/06_prediction.py"),
            file_info("app_pages/07_conclusion.py"),
        ],
        "L6_Source_Code_Model_Req_README": [
            file_info("requirements.txt"),
            file_info("README.md"),
            file_info("src/preprocessing.py"),
            file_info("src/numpy_logistic_regression.py"),
            file_info("src/inference.py"),
            file_info("src/monitoring.py"),
            file_info("models/best_model_stage09.joblib"),
            file_info("models/tuned_lr_stage09.joblib"),
            file_info("models/kmeans_persona_stage08.joblib"),
            file_info("models/preprocessor_stage05.joblib"),
            file_info("models/model_metadata.json"),
            file_info("models/drift_baseline_stage12.json"),
            file_info("tests/test_stage11_app.py"),
            file_info("tests/test_mlops_and_inference.py"),
        ],
        "L7_Pertanggungjawaban_Soal8": [
            file_info("docs/Laporan_Pertanggungjawaban_Ilmiah_Soal8.md"),
            file_info("docs/Laporan_Pertanggungjawaban_Ilmiah_Soal8.pdf"),
        ],
        "L8_Logbook": [file_info("LOGBOOK.md")],
        "L9_Refleksi_Individual": [
            file_info("docs/Refleksi_Individual.md"),
            file_info("docs/Refleksi_Individual.pdf"),
        ],
    }

    missing_files: List[str] = []
    for group_files in deliverables.values():
        for item in group_files:
            if not item["exists"] or item["bytes"] == 0:
                missing_files.append(item["path"])

    # 2. Verifikasi Integritas Data Mentah Read-Only (SHA-256 tidak berubah sejak Tahap 3)
    raw_csv_sha = hashlib.sha256((PROJECT_ROOT / "data" / "raw" / "data.csv").read_bytes()).hexdigest().upper()
    s03 = json.loads((PROJECT_ROOT / "outputs" / "stage03_summary.json").read_text(encoding="utf-8"))
    raw_intact = raw_csv_sha == s03["raw_files"]["csv_sha256"]

    # 3. Verifikasi Konsistensi Metrik Kanonik Lintas Tahap (Tahap 3, 6, 8, 9, 10, 11, 12)
    s06 = json.loads((PROJECT_ROOT / "outputs" / "stage06_summary.json").read_text(encoding="utf-8"))
    s08 = json.loads((PROJECT_ROOT / "outputs" / "stage08_summary.json").read_text(encoding="utf-8"))
    s09 = json.loads((PROJECT_ROOT / "outputs" / "stage09_summary.json").read_text(encoding="utf-8"))
    s10 = json.loads((PROJECT_ROOT / "outputs" / "stage10_summary.json").read_text(encoding="utf-8"))
    s12 = json.loads((PROJECT_ROOT / "outputs" / "stage12_test_report.json").read_text(encoding="utf-8"))
    meta = json.loads((PROJECT_ROOT / "models" / "model_metadata.json").read_text(encoding="utf-8"))

    consistency_checks = {
        "n_rows_4424": s03["dimensions"]["n_rows"] == 4424,
        "numpy_val_agreement_100pct": s06["parameter_alignment_C1"]["pred_agreement_val_pct"] == 100.0,
        "kmeans_k4_sil_03357": s08["kmeans_k4_silhouette"] == 0.3357,
        "test_roc_auc_consistent_meta_s09_s10_s12": (
            meta["test_roc_auc"]
            == s09["model_metadata"]["test_roc_auc"]
            == s10["calibration_metrics"]["Gradient Boosting (Tuned)"]["Test_ROCAUC"]
            == s12["reproduced_test_metrics"]["roc_auc"]
            == 0.9371
        ),
        "test_f1_t050_consistent_s09_s12": (
            s09["threshold_comparison"][0]["Test_F1"] == s12["reproduced_test_metrics"]["f1_t050"] == 0.8309
        ),
        "test_recall_t024_consistent_s09_s12": (
            s09["threshold_comparison"][2]["Test_Recall"] == s12["reproduced_test_metrics"]["recall_t024"] == 0.8832
        ),
        "test_ece_consistent_s10_s12": (
            abs(
                s10["calibration_metrics"]["Gradient Boosting (Tuned)"]["Test_ECE"]
                - s12["drift_monitoring_verification"]["healthy_test_cohort"]["calibration_health"]["ece"]
            )
            < 1e-4
        ),
        "raw_csv_sha256_immutable": raw_intact,
    }

    # 4. Hitung inventaris total berkas proyek
    counts = {
        "figures_png": len(list((PROJECT_ROOT / "outputs" / "figures").glob("*.png"))),
        "tables_csv": len(list((PROJECT_ROOT / "outputs").glob("*.csv"))),
        "summaries_json": len(list((PROJECT_ROOT / "outputs").glob("*.json"))),
        "models_files": len([f for f in (PROJECT_ROOT / "models").iterdir() if f.is_file()]),
        "src_py_files": len(list((PROJECT_ROOT / "src").glob("*.py"))),
        "app_pages_files": len(list((PROJECT_ROOT / "app_pages").glob("*.py"))),
        "docs_md_files": len(list((PROJECT_ROOT / "docs").rglob("*.md"))),
        "docs_pdf_files": len(list((PROJECT_ROOT / "docs").glob("*.pdf"))),
    }

    # 5. Audit isi Jupyter Notebook ter-eksekusi (0 sel error, semua 9 sel kode memiliki execution_count)
    nb = json.loads((PROJECT_ROOT / "notebooks" / "TAS_DropoutML_EndToEnd.ipynb").read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    nb_errors = [
        out
        for c in code_cells
        for out in c.get("outputs", [])
        if out.get("output_type") == "error"
    ]
    notebook_audit = {
        "total_cells": len(nb["cells"]),
        "code_cells": len(code_cells),
        "executed_code_cells": sum(1 for c in code_cells if c.get("execution_count") is not None),
        "error_outputs": len(nb_errors),
        "passed": len(nb_errors) == 0 and all(c.get("execution_count") is not None for c in code_cells),
    }

    # 6. Audit 15 referensi DOI pada Artikel Ilmiah
    art_text = (PROJECT_ROOT / "docs" / "Artikel_Ilmiah_TAS_DropoutML.md").read_text(encoding="utf-8")
    doi_count = art_text.count("https://doi.org/")
    article_audit = {
        "word_count_approx": len(art_text.split()),
        "verified_doi_links": doi_count,
        "has_abstrak_id": "## Abstrak" in art_text,
        "has_abstract_en": "## Abstract" in art_text,
        "has_all_6_sections": all(
            sec in art_text
            for sec in [
                "## 1. Pendahuluan",
                "## 2. Kajian Pustaka",
                "## 3. Metodologi Penelitian",
                "## 4. Hasil Penelitian",
                "## 5. Pembahasan",
                "## 6. Kesimpulan",
                "## Daftar Pustaka",
            ]
        ),
        "passed": doi_count == 15,
    }

    all_passed = (
        len(missing_files) == 0
        and all(consistency_checks.values())
        and notebook_audit["passed"]
        and article_audit["passed"]
    )

    summary = {
        "deliverables_checked": len(deliverables),
        "missing_or_empty_files": missing_files,
        "all_9_deliverables_present": len(missing_files) == 0,
        "consistency_checks": consistency_checks,
        "notebook_audit": notebook_audit,
        "article_audit": article_audit,
        "artifact_counts": counts,
        "all_audit_passed": all_passed,
    }
    OUTPUT_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if not all_passed:
        raise SystemExit(1)
    return summary


if __name__ == "__main__":
    run_final_audit()
