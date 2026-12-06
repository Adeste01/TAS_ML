"""
Pengujian Fungsional Otomatis Tahap 11 — Streamlit AppTest (7 Halaman + Prediksi + Validasi Error)
Proyek TAS BD003 – Machine Learning / RPS MR-446 (S2 Sains Data, FSM UKSW)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "streamlit_app.py"
OUTPUT_JSON = PROJECT_ROOT / "outputs" / "stage11_apptest_summary.json"


def run_all_tests() -> dict:
    results = {
        "app_file": str(APP_PATH),
        "pages_tested": [],
        "prediction_flow": {},
        "invalid_input_handling": {},
        "code_hygiene_checks": {},
        "all_passed": False,
    }

    # 1. Uji pemuatan awal (Home) dan navigasi ke seluruh 7 halaman
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run(timeout=30)
    assert not at.exception, f"Exception pada halaman awal (Home): {at.exception}"
    assert len(at.title) >= 1 and at.title[0].value == "Home"
    results["pages_tested"].append(
        {
            "page": "app_pages/01_home.py",
            "title": at.title[0].value,
            "metrics_count": len(at.metric),
            "exceptions": 0,
            "passed": True,
        }
    )

    page_specs = [
        ("app_pages/02_dataset.py", "Dataset"),
        ("app_pages/03_exploration.py", "Exploration"),
        ("app_pages/04_modelling.py", "Modelling"),
        ("app_pages/05_evaluation.py", "Evaluation"),
        ("app_pages/06_prediction.py", "Prediction"),
        ("app_pages/07_conclusion.py", "Conclusion"),
    ]

    for page_path, expected_title in page_specs:
        at.switch_page(page_path)
        at.run(timeout=30)
        assert not at.exception, f"Exception pada {page_path}: {at.exception}"
        assert len(at.title) >= 1 and at.title[0].value == expected_title, (
            f"Judul tidak cocok pada {page_path}: {at.title[0].value if at.title else None}"
        )
        results["pages_tested"].append(
            {
                "page": page_path,
                "title": at.title[0].value,
                "metrics_count": len(at.metric),
                "exceptions": 0,
                "passed": True,
            }
        )

    # 2. Uji alur interaktif lengkap pada Halaman 6 — Prediction
    at.switch_page("app_pages/06_prediction.py")
    at.run(timeout=30)
    assert not at.exception, f"Exception saat kembali ke Prediction: {at.exception}"

    # Klik preset Profil 1 (Risiko Tinggi)
    preset_btn = [b for b in at.button if "Profil 1" in b.label][0]
    preset_btn.click().run(timeout=30)
    assert not at.exception, f"Exception saat klik Preset 1: {at.exception}"

    # Submit formulir prediksi dengan model utama (GB Tuned)
    submit_btn = at.button(key="FormSubmitter:student_prediction_form-Jalankan Prediksi Risiko & Analisis SHAP Lokal")
    submit_btn.click().run(timeout=30)
    assert not at.exception, f"Exception saat submit prediksi Profil 1 (GB): {at.exception}"
    last_pred_gb = at.session_state["last_prediction"]
    assert last_pred_gb is not None, "last_prediction seharusnya terisi setelah submit valid!"
    assert last_pred_gb["risk_zone"]["zone_code"] == "MERAH"
    assert last_pred_gb["persona"]["cluster_code"] == "C1"
    assert last_pred_gb["probability_pct"] > 90.0
    assert len(last_pred_gb["explanation"]["top_contributions"]) == 8

    # Uji interaksi Simulator What-If langsung pada Profil 1 (ubah SPP -> Lancar & MK Lulus S2 -> 5)
    rid = at.session_state["pred_run_id"]
    at.selectbox(key=f"wi_spp_{rid}").set_value(1)
    at.selectbox(key=f"wi_debt_{rid}").set_value(0)
    at.slider(key=f"wi_app2_{rid}").set_value(5)
    at.slider(key=f"wi_grd2_{rid}").set_value(13.0).run(timeout=30)
    assert not at.exception, f"Exception saat interaksi simulator What-If: {at.exception}"
    wi_prob_metric = [m for m in at.metric if m.label == "Probabilitas Simulasi"][0]
    wi_prob_after = float(wi_prob_metric.value.replace("%", ""))
    assert wi_prob_after < 40.0, f"Simulasi What-If seharusnya menurunkan risiko drastis, didapat {wi_prob_after}%"

    # Uji Preset 3 (Risiko Rendah) + submit
    preset3_btn = [b for b in at.button if "Profil 3" in b.label][0]
    preset3_btn.click().run(timeout=30)
    assert not at.exception
    submit_btn = at.button(key="FormSubmitter:student_prediction_form-Jalankan Prediksi Risiko & Analisis SHAP Lokal")
    submit_btn.click().run(timeout=30)
    assert not at.exception
    last_pred_low = at.session_state["last_prediction"]
    assert last_pred_low is not None
    assert last_pred_low["risk_zone"]["zone_code"] == "HIJAU"
    assert last_pred_low["probability_pct"] < 10.0

    # Uji ganti model ke Logistic Regression (Tuned)
    at.selectbox(key="pred_model_selector").set_value("lr").run(timeout=30)
    assert not at.exception
    submit_btn = at.button(key="FormSubmitter:student_prediction_form-Jalankan Prediksi Risiko & Analisis SHAP Lokal")
    submit_btn.click().run(timeout=30)
    assert not at.exception
    last_pred_lr = at.session_state["last_prediction"]
    assert last_pred_lr is not None and last_pred_lr["model_key"] == "lr"

    results["prediction_flow"] = {
        "preset1_gb_prob_pct": last_pred_gb["probability_pct"],
        "preset1_gb_zone": last_pred_gb["risk_zone"]["zone_code"],
        "preset1_gb_persona": last_pred_gb["persona"]["cluster_code"],
        "preset1_shap_count": len(last_pred_gb["explanation"]["top_contributions"]),
        "preset1_what_if_after_prob_pct": wi_prob_after,
        "preset3_gb_prob_pct": last_pred_low["probability_pct"],
        "preset3_gb_zone": last_pred_low["risk_zone"]["zone_code"],
        "preset3_lr_prob_pct": last_pred_lr["probability_pct"],
        "passed": True,
    }

    # 3. Uji penanganan masukan tidak valid (MK Lulus Sem. 2 > MK Diambil Sem. 2)
    form_v = at.session_state["pred_form_version"]
    at.number_input(key=f"enr2_{form_v}").set_value(5)
    at.number_input(key=f"app2_{form_v}").set_value(10)
    submit_btn = at.button(key="FormSubmitter:student_prediction_form-Jalankan Prediksi Risiko & Analisis SHAP Lokal")
    submit_btn.click().run(timeout=30)
    assert not at.exception, f"Masukan tidak valid menyebabkan unhandled exception: {at.exception}"
    assert len(at.error) >= 1, "Seharusnya menampilkan st.error untuk masukan tidak valid!"
    err_text = at.error[0].value
    assert "Validasi Masukan Gagal" in err_text
    assert at.session_state["last_prediction"] is None

    results["invalid_input_handling"] = {
        "triggered_error_banner": True,
        "error_message_excerpt": err_text[:180],
        "unhandled_exceptions": 0,
        "passed": True,
    }

    # 4. Audit kebersihan kode Streamlit 1.65 (tidak ada use_container_width, tidak ada unsafe_allow_html)
    app_files = [APP_PATH, PROJECT_ROOT / "app_utils.py"] + sorted((PROJECT_ROOT / "app_pages").glob("*.py"))
    ucw_hits = []
    html_hits = []
    for fpath in app_files:
        txt = fpath.read_text(encoding="utf-8")
        if "use_container_width" in txt:
            ucw_hits.append(fpath.name)
        if "unsafe_allow_html" in txt:
            html_hits.append(fpath.name)

    assert len(ucw_hits) == 0, f"Ditemukan parameter usang use_container_width di: {ucw_hits}"
    assert len(html_hits) == 0, f"Ditemukan unsafe_allow_html di: {html_hits}"
    results["code_hygiene_checks"] = {
        "files_audited": len(app_files),
        "use_container_width_occurrences": len(ucw_hits),
        "unsafe_allow_html_occurrences": len(html_hits),
        "pages_directory_absent": not (PROJECT_ROOT / "pages").exists(),
        "config_toml_exists": (PROJECT_ROOT / ".streamlit" / "config.toml").exists(),
        "passed": True,
    }

    results["all_passed"] = True
    OUTPUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


if __name__ == "__main__":
    summary = run_all_tests()
    print("=== PENGUJIAN AUTOMATED STREAMLIT APPTEST TAHAP 11: SEMUA LULUS ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
