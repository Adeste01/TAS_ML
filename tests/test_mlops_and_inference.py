"""
Rangkaian Pengujian Otomatis MLOps, Inferensi, Edge Cases & Pemantauan Drift (Tahap 12)
Proyek TAS BD003 – Machine Learning / RPS MR-446 (S2 Sains Data, FSM UKSW)

Dapat dijalankan langsung via:
    python tests/test_mlops_and_inference.py
maupun via unittest / pytest.

Mencakup 5 kelompok uji menyeluruh:
  1. Persistensi, integritas SHA-256, pemuatan ulang model & reproduksibilitas metrik Test Set.
  2. Prediksi valid pada 4 profil mahasiswa baru (unseen test cases) + interpretasi SHAP & What-If.
  3. Penanganan masukan tidak valid (11 skenario error) & kasus batas ekstrem (4 boundary edge cases).
  4. Pengujian modul pemantauan Data Drift (PSI/KS) & kesehatan kalibrasi (cohort stabil vs drifted).
  5. Pemeriksaan eksistensi artefak wajib & struktur repositori MLOps.
"""

from __future__ import annotations

import json
import math
import sys
import time
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from inference import (  # noqa: E402
    BEST_MODEL_PATH,
    DEFAULT_EARLY_WARNING_THRESHOLD,
    DropoutPredictor,
    KMEANS_BUNDLE_PATH,
    METADATA_PATH,
    TUNED_LR_PATH,
    get_default_student_record,
    get_preset_profiles,
    validate_student_input,
)
from monitoring import (  # noqa: E402
    build_model_registry_manifest,
    evaluate_calibration_health,
    evaluate_cohort_drift,
    save_drift_baseline,
)
from preprocessing import load_raw_dataset  # noqa: E402


REPORT_JSON_PATH = PROJECT_ROOT / "outputs" / "stage12_test_report.json"


class TestMLOpsAndInference(unittest.TestCase):
    """Suite pengujian unit & integrasi MLOps untuk sistem DropoutML UKSW."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.predictor = DropoutPredictor()
        cls.X_all, cls.y_bin, cls.y_3c = load_raw_dataset()
        splits = json.loads(
            (PROJECT_ROOT / "data" / "processed" / "split_indices.json").read_text(encoding="utf-8")
        )
        cls.X_train = cls.X_all.iloc[splits["train"]].reset_index(drop=True)
        cls.X_val = cls.X_all.iloc[splits["val"]].reset_index(drop=True)
        cls.X_test = cls.X_all.iloc[splits["test"]].reset_index(drop=True)
        cls.y_test = cls.y_bin.iloc[splits["test"]].values

    # ==================== 1. PERSISTENSI & REPRODUKSIBILITAS MODEL ====================
    def test_01_model_artifacts_exist_and_reload(self) -> None:
        for path in [BEST_MODEL_PATH, TUNED_LR_PATH, KMEANS_BUNDLE_PATH, METADATA_PATH]:
            self.assertTrue(path.exists(), f"Artefak wajib tidak ditemukan: {path}")
            self.assertGreater(path.stat().st_size, 100)

        reloaded_gb = joblib.load(BEST_MODEL_PATH)
        p1 = self.predictor.best_model.predict_proba(self.X_test.iloc[:20])[:, 1]
        p2 = reloaded_gb.predict_proba(self.X_test.iloc[:20])[:, 1]
        np.testing.assert_allclose(p1, p2, atol=1e-12)

    def test_02_reproduce_stage09_test_metrics_exact(self) -> None:
        probs_test = self.predictor.best_model.predict_proba(self.X_test)[:, 1]
        auc = round(float(roc_auc_score(self.y_test, probs_test)), 4)
        f1_50 = round(float(f1_score(self.y_test, (probs_test >= 0.50).astype(int))), 4)
        rec_24 = round(float(recall_score(self.y_test, (probs_test >= 0.24).astype(int))), 4)

        self.assertAlmostEqual(auc, 0.9371, places=4)
        self.assertAlmostEqual(f1_50, 0.8309, places=4)
        self.assertAlmostEqual(rec_24, 0.8832, places=4)

        # Verifikasi determinisme 100% pada pemanggilan ulang
        probs_repeat = self.predictor.best_model.predict_proba(self.X_test)[:, 1]
        self.assertEqual(float(np.max(np.abs(probs_test - probs_repeat))), 0.0)

    def test_03_single_and_batch_latency_sla(self) -> None:
        rec = get_default_student_record()
        # Warm-up 1x lalu ukur 5x
        self.predictor.predict_single(rec)
        latencies = [self.predictor.predict_single(rec)["latency_ms"] for _ in range(5)]
        mean_single_ms = float(np.mean(latencies))
        self.assertLess(mean_single_ms, 500.0, f"Latensi inferensi tunggal terlalu tinggi: {mean_single_ms} ms")

        t0 = time.perf_counter()
        _ = self.predictor.best_model.predict_proba(self.X_test)
        batch_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(batch_ms, 1000.0, f"Latensi batch 664 terlalu tinggi: {batch_ms} ms")

    # ==================== 2. PREDIKSI VALID PADA 4 PROFIL BARU (UNSEEN) ====================
    def test_04_four_unseen_profiles_and_what_if(self) -> None:
        presets = get_preset_profiles()
        self.assertGreaterEqual(len(presets), 4)

        names = list(presets.keys())
        # Profil 1: Risiko Tinggi (SPP menunggak + gagal akademik)
        r1 = self.predictor.predict_single(presets[names[0]], threshold=0.24, model_key="gb")
        self.assertEqual(r1["risk_zone"]["zone_code"], "MERAH")
        self.assertEqual(r1["persona"]["cluster_code"], "C1")
        self.assertEqual(r1["predicted_class"], 1)
        self.assertGreater(r1["probability_pct"], 90.0)
        self.assertEqual(len(r1["explanation"]["top_contributions"]), 8)

        # Profil 2: Zona Pantauan Menengah
        r2 = self.predictor.predict_single(presets[names[1]], threshold=0.24, model_key="gb")
        self.assertEqual(r2["risk_zone"]["zone_code"], "KUNING")
        self.assertEqual(r2["predicted_class"], 1)
        self.assertTrue(24.0 <= r2["probability_pct"] < 50.0)

        # Profil 3: Risiko Rendah (Beasiswa & Lulus Penuh)
        r3 = self.predictor.predict_single(presets[names[2]], threshold=0.24, model_key="gb")
        self.assertEqual(r3["risk_zone"]["zone_code"], "HIJAU")
        self.assertEqual(r3["predicted_class"], 0)
        self.assertLess(r3["probability_pct"], 10.0)

        # Profil 4: Mahasiswa Dewasa Kelas Malam (bandingkan GB vs LR)
        r4_gb = self.predictor.predict_single(presets[names[3]], threshold=0.24, model_key="gb")
        r4_lr = self.predictor.predict_single(presets[names[3]], threshold=0.24, model_key="lr")
        self.assertTrue(0.0 <= r4_gb["probability_dropout"] <= 1.0)
        self.assertTrue(0.0 <= r4_lr["probability_dropout"] <= 1.0)
        self.assertEqual(len(r4_lr["explanation"]["top_contributions"]), 8)

        # Simulasi What-If pada Profil 1
        wi = self.predictor.simulate_what_if(
            presets[names[0]],
            overrides={
                "Tuition fees up to date": 1,
                "Debtor": 0,
                "Curricular units 2nd sem (approved)": 5,
                "Curricular units 2nd sem (grade)": 13.0,
            },
        )
        self.assertLess(wi["after"]["probability_dropout"], wi["before"]["probability_dropout"] - 0.50)
        self.assertIn("Non-Kausal", wi["disclaimer"])

    # ==================== 3. VALIDASI MASUKAN TIDAK VALID & EDGE CASES ====================
    def test_05_invalid_inputs_rejected_gracefully(self) -> None:
        base = get_default_student_record()

        # 1. Bukan dict/mapping
        ok, errs = validate_student_input(["not", "a", "dict"])  # type: ignore[arg-type]
        self.assertFalse(ok)
        self.assertGreaterEqual(len(errs), 1)

        # 2. Kolom wajib hilang
        missing = dict(base)
        del missing["Tuition fees up to date"]
        ok, errs = validate_student_input(missing)
        self.assertFalse(ok)

        # 3. Nilai NaN, Inf, string, boolean
        for bad_val in [float("nan"), float("inf"), float("-inf"), "dua puluh", True]:
            rec = dict(base)
            rec["Age at enrollment"] = bad_val
            ok, _ = validate_student_input(rec)
            self.assertFalse(ok, f"Seharusnya menolak nilai tidak valid: {bad_val!r}")

        # 4. Kolom biner di luar {0, 1}
        rec_bin = dict(base)
        rec_bin["Tuition fees up to date"] = 2
        ok, _ = validate_student_input(rec_bin)
        self.assertFalse(ok)

        # 5. Kode nominal negatif / pecahan
        for bad_course in [-10, 9500.5]:
            rec_nom = dict(base)
            rec_nom["Course"] = bad_course
            ok, _ = validate_student_input(rec_nom)
            self.assertFalse(ok)

        # 6. Di luar rentang domain (usia, nilai seleksi, nilai semester, jumlah negatif)
        out_of_bounds_cases = [
            ("Age at enrollment", 12),
            ("Age at enrollment", 95),
            ("Admission grade", 215.0),
            ("Curricular units 2nd sem (grade)", 22.5),
            ("Curricular units 1st sem (enrolled)", -2),
        ]
        for col, val in out_of_bounds_cases:
            rec_oob = dict(base)
            rec_oob[col] = val
            ok, _ = validate_student_input(rec_oob)
            self.assertFalse(ok, f"Seharusnya menolak out-of-bounds {col}={val}")

        # 7. Inkonsistensi logis akademik (approved > enrolled; app==0 & grade>0; app>0 & grade==0)
        rec_gt = dict(base)
        rec_gt["Curricular units 2nd sem (enrolled)"] = 5
        rec_gt["Curricular units 2nd sem (approved)"] = 7
        with self.assertRaises(ValueError):
            self.predictor.predict_single(rec_gt)

        rec_zero_grade = dict(base)
        rec_zero_grade["Curricular units 1st sem (approved)"] = 0
        rec_zero_grade["Curricular units 1st sem (grade)"] = 12.5
        ok, _ = validate_student_input(rec_zero_grade)
        self.assertFalse(ok)

        rec_pos_zero = dict(base)
        rec_pos_zero["Curricular units 2nd sem (approved)"] = 4
        rec_pos_zero["Curricular units 2nd sem (grade)"] = 0.0
        ok, _ = validate_student_input(rec_pos_zero)
        self.assertFalse(ok)

        # 8. Ambang keputusan & model_key tidak valid
        with self.assertRaises(ValueError):
            self.predictor.predict_single(base, threshold=0.0)
        with self.assertRaises(ValueError):
            self.predictor.predict_single(base, threshold=1.0)
        with self.assertRaises(ValueError):
            self.predictor.predict_single(base, model_key="random_forest")

    def test_06_boundary_edge_cases_and_regression_checks(self) -> None:
        base = get_default_student_record()

        # Edge Case A: Mahasiswa 0 SKS / 0 lulus / nilai 0.0 (zero-load)
        zero_load = dict(base)
        for prefix in ("Curricular units 1st sem", "Curricular units 2nd sem"):
            zero_load[f"{prefix} (enrolled)"] = 0
            zero_load[f"{prefix} (evaluations)"] = 0
            zero_load[f"{prefix} (approved)"] = 0
            zero_load[f"{prefix} (grade)"] = 0.0
        res_zero = self.predictor.predict_single(zero_load)
        self.assertFalse(math.isnan(res_zero["probability_dropout"]))
        self.assertTrue(0.0 <= res_zero["probability_dropout"] <= 1.0)

        # Edge Case B: Kode kategori Course belum pernah terlihat (unseen category -> infrequent)
        unseen_course = dict(base)
        unseen_course["Course"] = 99999
        res_unseen = self.predictor.predict_single(unseen_course)
        self.assertTrue(0.0 <= res_unseen["probability_dropout"] <= 1.0)

        # Edge Case C: Regresi perbaikan bug _cast_to_str() Tahap 9 (kode nominal 9500.0 vs 9500 identik!)
        float_nom = dict(base)
        float_nom["Course"] = 9500.0
        float_nom["Application mode"] = 1.0
        res_int = self.predictor.predict_single(base)
        res_flt = self.predictor.predict_single(float_nom)
        self.assertEqual(res_int["probability_dropout"], res_flt["probability_dropout"])

        # Edge Case D: Seluruh 664 baris Test Set riil lolos validasi 100%
        invalid_count = sum(
            1 for _, row in self.X_test.iterrows() if not validate_student_input(row.to_dict())[0]
        )
        self.assertEqual(invalid_count, 0)

    # ==================== 4. PEMANTAUAN DATA DRIFT & KALIBRASI (MLOPS) ====================
    def test_07_drift_monitoring_stable_vs_shifted_cohort(self) -> None:
        prob_train = self.predictor.best_model.predict_proba(self.X_train)[:, 1]
        prob_test = self.predictor.best_model.predict_proba(self.X_test)[:, 1]

        # A. Kohort sehat: Train vs Test Set -> tidak boleh ada drift signifikan
        drift_healthy = evaluate_cohort_drift(self.X_train, self.X_test, prob_train, prob_test)
        self.assertEqual(drift_healthy["overall_status"], "STABIL")
        self.assertLess(drift_healthy["max_psi"], 0.10)

        # B. Kesehatan kalibrasi Test Set -> SEHAT (ECE 0,0267 <= 0,05)
        cal_health = evaluate_calibration_health(self.y_test, prob_test)
        self.assertEqual(cal_health["status"], "SEHAT")
        self.assertLess(cal_health["ece"], 0.05)

        # C. Simulasi kohort terdampak krisis ekonomi/akademik -> wajib memicu ALERT_DRIFT_SIGNIFIKAN
        X_drifted = self.X_test.copy()
        X_drifted["Tuition fees up to date"] = 0
        X_drifted["Debtor"] = 1
        X_drifted["Curricular units 2nd sem (approved)"] = np.maximum(
            X_drifted["Curricular units 2nd sem (approved)"] - 3, 0
        )
        X_drifted["Curricular units 2nd sem (grade)"] = np.where(
            X_drifted["Curricular units 2nd sem (approved)"] == 0,
            0.0,
            np.clip(X_drifted["Curricular units 2nd sem (grade)"] - 2.5, 10.0, 20.0),
        )
        prob_drifted = self.predictor.best_model.predict_proba(X_drifted)[:, 1]
        drift_alert = evaluate_cohort_drift(self.X_train, X_drifted, prob_train, prob_drifted)
        self.assertEqual(drift_alert["overall_status"], "ALERT_DRIFT_SIGNIFIKAN")
        self.assertGreaterEqual(drift_alert["max_psi"], 0.20)
        self.assertIn("Tuition fees up to date", drift_alert["alert_features"])
        self.assertIn("predicted_probability", drift_alert["alert_features"])


def generate_stage12_artifacts_and_run() -> dict:
    """Menjalankan seluruh suite unittest, menyimpan baseline drift, dan menulis laporan JSON terverifikasi."""
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestMLOpsAndInference)
    runner = unittest.TextTestRunner(verbosity=2)
    t0 = time.perf_counter()
    test_result = runner.run(suite)
    elapsed_sec = round(time.perf_counter() - t0, 2)

    # Kumpulkan ringkasan terverifikasi dari eksekusi nyata untuk laporan Tahap 12
    predictor = DropoutPredictor()
    X_all, y_bin, _ = load_raw_dataset()
    splits = json.loads(
        (PROJECT_ROOT / "data" / "processed" / "split_indices.json").read_text(encoding="utf-8")
    )
    X_train = X_all.iloc[splits["train"]].reset_index(drop=True)
    X_test = X_all.iloc[splits["test"]].reset_index(drop=True)
    y_test = y_bin.iloc[splits["test"]].values

    prob_train = predictor.best_model.predict_proba(X_train)[:, 1]
    prob_test = predictor.best_model.predict_proba(X_test)[:, 1]

    drift_healthy = evaluate_cohort_drift(X_train, X_test, prob_train, prob_test)
    cal_health = evaluate_calibration_health(y_test, prob_test)

    X_drifted = X_test.copy()
    X_drifted["Tuition fees up to date"] = 0
    X_drifted["Debtor"] = 1
    X_drifted["Curricular units 2nd sem (approved)"] = np.maximum(
        X_drifted["Curricular units 2nd sem (approved)"] - 3, 0
    )
    X_drifted["Curricular units 2nd sem (grade)"] = np.where(
        X_drifted["Curricular units 2nd sem (approved)"] == 0,
        0.0,
        np.clip(X_drifted["Curricular units 2nd sem (grade)"] - 2.5, 10.0, 20.0),
    )
    prob_drifted = predictor.best_model.predict_proba(X_drifted)[:, 1]
    drift_simulated = evaluate_cohort_drift(X_train, X_drifted, prob_train, prob_drifted)

    # Ringkasan 4 profil uji baru (unseen test cases)
    unseen_summary = []
    for name, rec in get_preset_profiles().items():
        res_gb = predictor.predict_single(rec, threshold=DEFAULT_EARLY_WARNING_THRESHOLD, model_key="gb")
        res_lr = predictor.predict_single(rec, threshold=DEFAULT_EARLY_WARNING_THRESHOLD, model_key="lr")
        unseen_summary.append(
            {
                "profile_name": name,
                "gb_prob_pct": res_gb["probability_pct"],
                "gb_zone": res_gb["risk_zone"]["zone_code"],
                "gb_pred_class": res_gb["predicted_class"],
                "persona_code": res_gb["persona"]["cluster_code"],
                "persona_name": res_gb["persona"]["persona_name"],
                "top3_shap": res_gb["explanation"]["top_contributions"][:3],
                "lr_prob_pct": res_lr["probability_pct"],
                "latency_ms": res_gb["latency_ms"],
            }
        )

    # Simpan baseline drift + registry SHA-256 ke models/
    manifest = build_model_registry_manifest()
    baseline_path = save_drift_baseline(
        {
            "created_stage": "Tahap 12 — Basic MLOps",
            "reference_cohort": "Train Set (n=3096, random_state=42)",
            "baseline_evaluation_cohort": "Test Set (n=664)",
            "model_registry_manifest": manifest,
            "baseline_test_drift": drift_healthy,
            "baseline_test_calibration": cal_health,
            "psi_thresholds": {
                "stable_lt": 0.10,
                "warning_between": [0.10, 0.20],
                "alert_ge": 0.20,
            },
            "calibration_thresholds": {
                "healthy_ece_le": 0.05,
                "recalibrate_ece_between": [0.05, 0.08],
                "retrain_ece_gt": 0.08,
            },
        }
    )

    report = {
        "tests_run": test_result.testsRun,
        "failures": len(test_result.failures),
        "errors": len(test_result.errors),
        "all_passed": test_result.wasSuccessful(),
        "elapsed_sec": elapsed_sec,
        "reproduced_test_metrics": {
            "roc_auc": round(float(roc_auc_score(y_test, prob_test)), 4),
            "f1_t050": round(float(f1_score(y_test, (prob_test >= 0.50).astype(int))), 4),
            "recall_t024": round(float(recall_score(y_test, (prob_test >= 0.24).astype(int))), 4),
        },
        "unseen_4_profiles": unseen_summary,
        "drift_monitoring_verification": {
            "healthy_test_cohort": {
                "overall_status": drift_healthy["overall_status"],
                "max_psi": drift_healthy["max_psi"],
                "prediction_psi": drift_healthy["prediction_drift"]["psi"],
                "calibration_health": cal_health,
            },
            "simulated_crisis_cohort": {
                "overall_status": drift_simulated["overall_status"],
                "max_psi": drift_simulated["max_psi"],
                "prediction_psi": drift_simulated["prediction_drift"]["psi"],
                "alert_features": drift_simulated["alert_features"],
                "cur_flagged_t024_pct": drift_simulated["prediction_drift"]["cur_flagged_t024_pct"],
            },
        },
        "drift_baseline_file": str(baseline_path),
        "model_registry_count": len(manifest),
    }

    REPORT_JSON_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== RINGKASAN LAPORAN PENGUJIAN MLOPS TAHAP 12 ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not test_result.wasSuccessful():
        sys.exit(1)
    return report


if __name__ == "__main__":
    generate_stage12_artifacts_and_run()
