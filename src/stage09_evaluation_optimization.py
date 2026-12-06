"""
Tahap 9 — Evaluasi, Validasi, dan Optimasi Model Lanjutan
Proyek TAS BD003 – Machine Learning / RPS MR-446 (S2 Sains Data, FSM UKSW)

Mencakup seluruh 10 eksperimen wajib Soal 6 TAS secara bebas data leakage:
1. Stratified 5-Fold Cross-Validation & Hyperparameter Tuning 4 kandidat teratas:
   (XGBoost, Gradient Boosting, Logistic Regression, Random Forest).
2. Analisis Regularisasi (perbandingan sebelum vs sesudah tuning/regularisasi).
3. Optimasi Ambang Keputusan Berbasis Biaya (Threshold Tuning pada Validation Set saja!).
4. Analisis Bias-Variance & Learning Curves (10%..100% data latih).
5. Feature Importance awal model terbaik (dilanjutkan SHAP & Permutation di Tahap 10).
6. Error Analysis mendalam (Confusion Matrix, profil FP/FN, & Analisis Sensitivitas Sub-Kelompok 'Enrolled').
7. Ablation Study Ganda:
   (a) Early-Stage Temporal Ablation: T0 (Pra-Kuliah) vs T1 (+Sem. 1) vs T2 (+Sem. 2).
   (b) Component Ablation: Full vs tanpa FE, tanpa OHE Nominal, tanpa Finansial, tanpa Makroekonomi.
8. Analisis Efisiensi Komputasi (waktu latih, latensi inferensi tunggal & batch, ukuran model).
9. Robustness Analysis: (a) Injeksi derau Gaussian, (b) Stres Missing Values acak 5–20%,
   (c) Stabilitas multi-seed (5 seed berbeda).
10. Penyimpanan model final terbaik, model klaster persona K-Means, dan metadata JSON.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    learning_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from preprocessing import (
    PROJECT_ROOT,
    RANDOM_STATE,
    T0_PRE_ENROLLMENT_COLS,
    T1_SEM1_ADDED_COLS,
    T2_SEM2_ADDED_COLS,
    build_preprocessor,
    load_raw_dataset,
)
from stage08_unsupervised_dimred import PROFILE_FEATURES


PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"


def eval_all(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "F2": round(float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
        "PR_AUC": round(float(average_precision_score(y_true, y_prob)), 4),
        "Log_Loss": round(float(log_loss(y_true, y_prob)), 4),
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Muat data mentah & indeks partisi konsisten Tahap 5
    X_all, y_bin_all, y_3c_all = load_raw_dataset()
    split_data = json.loads((PROCESSED_DIR / "split_indices.json").read_text(encoding="utf-8"))
    train_idx = np.array(split_data["train"])
    val_idx = np.array(split_data["val"])
    test_idx = np.array(split_data["test"])

    X_train = X_all.iloc[train_idx].reset_index(drop=True)
    y_train = y_bin_all.iloc[train_idx].values
    y3_train = y_3c_all.iloc[train_idx].values

    X_val = X_all.iloc[val_idx].reset_index(drop=True)
    y_val = y_bin_all.iloc[val_idx].values
    y3_val = y_3c_all.iloc[val_idx].values

    X_test = X_all.iloc[test_idx].reset_index(drop=True)
    y_test = y_bin_all.iloc[test_idx].values
    y3_test = y_3c_all.iloc[test_idx].values

    input_cols = list(X_train.columns)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    def make_pipe(clf, cols=None, use_fe=True, encode_nom=True):
        use_cols = input_cols if cols is None else cols
        return Pipeline(
            [
                (
                    "preprocessor",
                    build_preprocessor(
                        input_columns=use_cols,
                        use_feature_engineering=use_fe,
                        encode_nominal=encode_nom,
                        min_frequency=20,
                        scale_numeric=True,
                    ),
                ),
                ("classifier", clf),
            ]
        )

    # ==================== 1. HYPERPARAMETER TUNING (4 KANDIDAT TERATAS) ====================
    print("=== [1/6] Menjalankan Hyperparameter Tuning 5-Fold Stratified CV pada Train ===", flush=True)
    tuning_configs = [
        (
            "XGBoost (Tuned)",
            XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=4),
            {
                "classifier__n_estimators": [120, 200, 300],
                "classifier__learning_rate": [0.03, 0.05, 0.08],
                "classifier__max_depth": [3, 4, 5],
                "classifier__min_child_weight": [1, 3, 5],
                "classifier__subsample": [0.75, 0.85, 1.0],
                "classifier__colsample_bytree": [0.65, 0.80, 1.0],
                "classifier__reg_lambda": [1.0, 3.0, 10.0],
                "classifier__reg_alpha": [0.0, 0.5, 2.0],
            },
            "random",
            28,
        ),
        (
            "Gradient Boosting (Tuned)",
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {
                "classifier__n_estimators": [100, 150, 220],
                "classifier__learning_rate": [0.03, 0.05, 0.08],
                "classifier__max_depth": [2, 3, 4],
                "classifier__min_samples_leaf": [5, 12, 25],
                "classifier__subsample": [0.8, 1.0],
            },
            "random",
            18,
        ),
        (
            "Logistic Regression (Tuned)",
            LogisticRegression(solver="saga", max_iter=3000, random_state=RANDOM_STATE),
            {
                "classifier__C": [0.05, 0.1, 0.25, 0.5, 1.0, 2.0],
                "classifier__l1_ratio": [0.0, 0.5, 1.0],
            },
            "grid",
            None,
        ),
        (
            "Random Forest (Tuned)",
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "classifier__n_estimators": [200, 300],
                "classifier__max_depth": [8, 12, 16, None],
                "classifier__min_samples_leaf": [2, 5, 10],
                "classifier__max_features": ["sqrt", 0.3],
            },
            "random",
            18,
        ),
    ]

    tuned_models = {}
    tuning_rows = []
    stage07_df = pd.read_csv(OUTPUT_DIR / "stage07_supervised_results.csv")
    stage07_map = {
        "XGBoost (Tuned)": "XGBoost",
        "Gradient Boosting (Tuned)": "Gradient Boosting",
        "Logistic Regression (Tuned)": "Logistic Regression",
        "Random Forest (Tuned)": "Random Forest",
    }

    for name, base_clf, param_space, mode, n_iter in tuning_configs:
        pipe = make_pipe(base_clf)
        t0 = time.perf_counter()
        if mode == "grid":
            search = GridSearchCV(
                pipe, param_space, cv=cv, scoring="roc_auc", n_jobs=1, refit=True
            )
        else:
            search = RandomizedSearchCV(
                pipe,
                param_space,
                n_iter=n_iter,
                cv=cv,
                scoring="roc_auc",
                random_state=RANDOM_STATE,
                n_jobs=1,
                refit=True,
            )
        search.fit(X_train, y_train)
        search_sec = time.perf_counter() - t0

        best_est = search.best_estimator_
        tuned_models[name] = best_est

        # Ukur waktu latih ulang model terbaik & latensi prediksi
        t_f0 = time.perf_counter()
        best_est.fit(X_train, y_train)
        fit_sec = time.perf_counter() - t_f0

        t_p0 = time.perf_counter()
        p_val = best_est.predict_proba(X_val)[:, 1]
        pred_batch_ms = (time.perf_counter() - t_p0) * 1000.0

        t_s0 = time.perf_counter()
        _ = best_est.predict_proba(X_val.iloc[[0]])[:, 1]
        pred_single_ms = (time.perf_counter() - t_s0) * 1000.0

        p_train = best_est.predict_proba(X_train)[:, 1]
        p_test = best_est.predict_proba(X_test)[:, 1]

        m_tr = eval_all(y_train, p_train)
        m_va = eval_all(y_val, p_val)
        m_te = eval_all(y_test, p_test)

        # Bandingkan terhadap skor sebelum tuning (Tahap 7)
        orig_row = stage07_df[stage07_df["Model"] == stage07_map[name]].iloc[0]
        best_idx = search.best_index_
        cv_mean = float(search.cv_results_["mean_test_score"][best_idx])
        cv_std = float(search.cv_results_["std_test_score"][best_idx])

        clean_params = {k.replace("classifier__", ""): v for k, v in search.best_params_.items()}
        tuning_rows.append(
            {
                "Model": name,
                "Best_Params": json.dumps(clean_params),
                "CV5_ROCAUC_Before": round(float(orig_row["CV5_ROCAUC_Mean"]), 4),
                "CV5_ROCAUC_After": round(cv_mean, 4),
                "CV5_ROCAUC_Std": round(cv_std, 4),
                "Delta_CV5_ROCAUC": round(cv_mean - float(orig_row["CV5_ROCAUC_Mean"]), 4),
                "Train_F1_Before": round(float(orig_row["Train_F1"]), 4),
                "Train_F1_After": m_tr["F1"],
                "Val_F1_Before": round(float(orig_row["Val_F1"]), 4),
                "Val_F1_After": m_va["F1"],
                "Val_ROCAUC_After": m_va["ROC_AUC"],
                "Val_PRAUC_After": m_va["PR_AUC"],
                "Val_LogLoss_After": m_va["Log_Loss"],
                "Test_Acc_After": m_te["Accuracy"],
                "Test_Recall_After": m_te["Recall"],
                "Test_F1_After": m_te["F1"],
                "Test_ROCAUC_After": m_te["ROC_AUC"],
                "Test_PRAUC_After": m_te["PR_AUC"],
                "Gap_Train_Val_F1": round(m_tr["F1"] - m_va["F1"], 4),
                "Fit_Time_Sec": round(fit_sec, 4),
                "Pred_Batch664_ms": round(pred_batch_ms, 2),
                "Pred_Single_ms": round(pred_single_ms, 2),
                "Search_Time_Sec": round(search_sec, 2),
            }
        )
        print(
            f"[TUNED] {name:<28} | CV5 AUC: {orig_row['CV5_ROCAUC_Mean']:.4f} -> {cv_mean:.4f}±{cv_std:.4f} "
            f"| Val AUC={m_va['ROC_AUC']:.4f} F1={m_va['F1']:.4f} | Test AUC={m_te['ROC_AUC']:.4f} F1={m_te['F1']:.4f} "
            f"| Gap={m_tr['F1'] - m_va['F1']:.4f} | fit={fit_sec:.2f}s",
            flush=True,
        )

    tuning_df = pd.DataFrame(tuning_rows).sort_values("CV5_ROCAUC_After", ascending=False).reset_index(drop=True)
    tuning_df.to_csv(OUTPUT_DIR / "stage09_tuning_results.csv", index=False, encoding="utf-8-sig")

    # Pilih model juara berdasarkan skor tertinggi CV5 ROC-AUC (bebas intip Test!)
    best_model_name = str(tuning_df.loc[0, "Model"])
    best_model = tuned_models[best_model_name]
    best_lr = tuned_models["Logistic Regression (Tuned)"]
    best_rf = tuned_models["Random Forest (Tuned)"]
    print(f"--> Model Terbaik Terpilih (berdasarkan CV5 ROC-AUC): {best_model_name}", flush=True)

    # ==================== 2. COST-SENSITIVE THRESHOLD TUNING (HANYA PADA VALIDATION!) ====================
    print("=== [2/6] Optimasi Ambang Keputusan Berbasis Biaya (Validation Set) ===", flush=True)
    p_val_best = best_model.predict_proba(X_val)[:, 1]
    p_test_best = best_model.predict_proba(X_test)[:, 1]

    thresholds = np.linspace(0.15, 0.85, 71)
    th_rows = []
    for th in thresholds:
        m = eval_all(y_val, p_val_best, threshold=float(th))
        th_rows.append({"Threshold": round(float(th), 3), **m})
    th_df = pd.DataFrame(th_rows)
    th_df.to_csv(OUTPUT_DIR / "stage09_threshold_curve_val.csv", index=False, encoding="utf-8-sig")

    th_f1_opt = float(th_df.loc[th_df["F1"].idxmax(), "Threshold"])
    # Ambang peringatan dini (F2-score, bobot Recall 2x Precision — menekan False Negative!)
    th_f2_opt = float(th_df.loc[th_df["F2"].idxmax(), "Threshold"])
    # Ambang operasional seimbang: Recall >= 0.78 dengan F1 tertinggi di Validation
    cand_rec = th_df[th_df["Recall"] >= 0.78]
    th_early_warn = float(cand_rec.loc[cand_rec["F1"].idxmax(), "Threshold"]) if len(cand_rec) > 0 else th_f2_opt

    threshold_comparison = []
    for lbl, th in [
        ("Baku (t = 0,50)", 0.50),
        (f"Optimal F1 Validasi (t = {th_f1_opt:.2f})", th_f1_opt),
        (f"Peringatan Dini / Cost-Sensitive (t = {th_early_warn:.2f})", th_early_warn),
        (f"Optimal F2 Validasi (t = {th_f2_opt:.2f})", th_f2_opt),
    ]:
        mv = eval_all(y_val, p_val_best, threshold=th)
        mt = eval_all(y_test, p_test_best, threshold=th)
        cm_t = confusion_matrix(y_test, (p_test_best >= th).astype(int))
        tn, fp, fn, tp = cm_t.ravel()
        threshold_comparison.append(
            {
                "Strategi_Ambang": lbl,
                "Threshold": round(th, 3),
                "Val_Precision": mv["Precision"],
                "Val_Recall": mv["Recall"],
                "Val_F1": mv["F1"],
                "Val_F2": mv["F2"],
                "Test_Acc": mt["Accuracy"],
                "Test_Precision": mt["Precision"],
                "Test_Recall": mt["Recall"],
                "Test_F1": mt["F1"],
                "Test_F2": mt["F2"],
                "Test_TN": int(tn),
                "Test_FP": int(fp),
                "Test_FN": int(fn),
                "Test_TP": int(tp),
            }
        )
    th_comp_df = pd.DataFrame(threshold_comparison)
    th_comp_df.to_csv(OUTPUT_DIR / "stage09_threshold_comparison.csv", index=False, encoding="utf-8-sig")

    # ==================== 3. BIAS-VARIANCE & LEARNING CURVES ====================
    print("=== [3/6] Menghitung Learning Curves (5-Fold Stratified CV) ===", flush=True)
    lc_sizes_frac = np.array([0.12, 0.25, 0.45, 0.65, 0.82, 1.0])
    lc_results = {}
    for lc_name, est in [
        (best_model_name, best_model),
        ("Logistic Regression (Tuned)", best_lr),
        ("Random Forest (Tuned)", best_rf),
    ]:
        sizes, tr_sc, va_sc = learning_curve(
            est,
            X_train,
            y_train,
            train_sizes=lc_sizes_frac,
            cv=cv,
            scoring="roc_auc",
            n_jobs=1,
            shuffle=True,
            random_state=RANDOM_STATE,
        )
        lc_results[lc_name] = {
            "train_sizes": sizes.tolist(),
            "train_mean": np.round(tr_sc.mean(axis=1), 4).tolist(),
            "train_std": np.round(tr_sc.std(axis=1), 4).tolist(),
            "cv_mean": np.round(va_sc.mean(axis=1), 4).tolist(),
            "cv_std": np.round(va_sc.std(axis=1), 4).tolist(),
        }

    # ==================== 4. ERROR ANALYSIS & SENSITIVITAS SUB-KELOMPOK 'ENROLLED' ====================
    print("=== [4/6] Melakukan Error Analysis & Sensitivitas Sub-Kelompok Enrolled ===", flush=True)
    # Analisis pada Test Set dengan ambang optimal peringatan dini (th_early_warn) & baku (0.50)
    err_df = X_test.copy()
    err_df["y_true"] = y_test
    err_df["Target_3class"] = y3_test
    err_df["prob_dropout"] = p_test_best
    err_df["pred_050"] = (p_test_best >= 0.50).astype(int)
    err_df["pred_opt"] = (p_test_best >= th_early_warn).astype(int)

    # Distribusi probabilitas risiko terpisah untuk Graduate, Enrolled, Dropout pada Test Set
    subgroup_prob_stats = {}
    for cls in ["Graduate", "Enrolled", "Dropout"]:
        probs_c = err_df.loc[err_df["Target_3class"] == cls, "prob_dropout"]
        subgroup_prob_stats[cls] = {
            "n": int(len(probs_c)),
            "mean_prob": round(float(probs_c.mean()), 4),
            "median_prob": round(float(probs_c.median()), 4),
            "q25_prob": round(float(probs_c.quantile(0.25)), 4),
            "q75_prob": round(float(probs_c.quantile(0.75)), 4),
            "pct_flagged_at_050": round(float((probs_c >= 0.50).mean() * 100), 2),
            "pct_flagged_at_opt": round(float((probs_c >= th_early_warn).mean() * 100), 2),
        }

    # Evaluasi sensitivitas biner murni tanpa Enrolled (Graduate vs Dropout) pada Test Set
    mask_no_enr = err_df["Target_3class"] != "Enrolled"
    metrics_no_enrolled_test = eval_all(
        err_df.loc[mask_no_enr, "y_true"].values,
        err_df.loc[mask_no_enr, "prob_dropout"].values,
        threshold=0.50,
    )

    # Dekomposisi False Positives & False Negatives pada ambang baku (0.50) dan ambang optimal
    def analyze_errors(pred_col: str) -> dict:
        fp_sub = err_df[(err_df["y_true"] == 0) & (err_df[pred_col] == 1)]
        fn_sub = err_df[(err_df["y_true"] == 1) & (err_df[pred_col] == 0)]
        tp_sub = err_df[(err_df["y_true"] == 1) & (err_df[pred_col] == 1)]
        tn_sub = err_df[(err_df["y_true"] == 0) & (err_df[pred_col] == 0)]
        fp_from_enrolled_pct = round(float((fp_sub["Target_3class"] == "Enrolled").mean() * 100), 2) if len(fp_sub) > 0 else 0.0
        return {
            "counts": {"TN": len(tn_sub), "FP": len(fp_sub), "FN": len(fn_sub), "TP": len(tp_sub)},
            "fp_from_enrolled_count": int((fp_sub["Target_3class"] == "Enrolled").sum()),
            "fp_from_enrolled_pct": fp_from_enrolled_pct,
            "fp_mean_approved_s2": round(float(fp_sub["Curricular units 2nd sem (approved)"].mean()), 2) if len(fp_sub) else None,
            "fn_mean_approved_s2": round(float(fn_sub["Curricular units 2nd sem (approved)"].mean()), 2) if len(fn_sub) else None,
            "fn_pct_spp_lancar": round(float(fn_sub["Tuition fees up to date"].mean() * 100), 1) if len(fn_sub) else None,
            "tp_pct_spp_lancar": round(float(tp_sub["Tuition fees up to date"].mean() * 100), 1) if len(tp_sub) else None,
            "fn_mean_grade_s2": round(float(fn_sub["Curricular units 2nd sem (grade)"].mean()), 2) if len(fn_sub) else None,
            "tp_mean_grade_s2": round(float(tp_sub["Curricular units 2nd sem (grade)"].mean()), 2) if len(tp_sub) else None,
        }

    error_analysis = {
        "at_threshold_050": analyze_errors("pred_050"),
        "at_threshold_early_warn": analyze_errors("pred_opt"),
        "subgroup_probability_profile_test": subgroup_prob_stats,
        "test_metrics_excluding_enrolled_at_050": metrics_no_enrolled_test,
    }

    # ==================== 5. ABLATION STUDY (TEMPORAL T0/T1/T2 & KOMPONEN) ====================
    print("=== [5/6] Menjalankan Early-Stage Temporal Ablation & Component Ablation Study ===", flush=True)
    best_xgb_params = best_model.named_steps["classifier"].get_params()
    best_lr_params = best_lr.named_steps["classifier"].get_params()

    temporal_blocks = [
        ("T0: Pra-Kuliah (Pendaftaran Saja)", T0_PRE_ENROLLMENT_COLS),
        ("T1: Pra-Kuliah + Akhir Semester 1", T0_PRE_ENROLLMENT_COLS + T1_SEM1_ADDED_COLS),
        ("T2: Lengkap (+ Akhir Semester 2)", T0_PRE_ENROLLMENT_COLS + T1_SEM1_ADDED_COLS + T2_SEM2_ADDED_COLS),
    ]
    temporal_rows = []
    for blk_label, blk_cols in temporal_blocks:
        for mdl_label, clf_obj in [
            (best_model_name, best_model.named_steps["classifier"].__class__(**best_xgb_params)),
            ("Logistic Regression (Tuned)", LogisticRegression(**best_lr_params)),
        ]:
            p_blk = make_pipe(clf_obj, cols=blk_cols, use_fe=True, encode_nom=True)
            p_blk.fit(X_train[blk_cols], y_train)
            pv = p_blk.predict_proba(X_val[blk_cols])[:, 1]
            pt = p_blk.predict_proba(X_test[blk_cols])[:, 1]
            mv = eval_all(y_val, pv)
            mt = eval_all(y_test, pt)
            temporal_rows.append(
                {
                    "Fase_Waktu": blk_label,
                    "Model": mdl_label,
                    "Fitur_Asli": len(blk_cols),
                    "Val_Acc": mv["Accuracy"],
                    "Val_Recall": mv["Recall"],
                    "Val_F1": mv["F1"],
                    "Val_ROCAUC": mv["ROC_AUC"],
                    "Val_PRAUC": mv["PR_AUC"],
                    "Test_Acc": mt["Accuracy"],
                    "Test_Recall": mt["Recall"],
                    "Test_F1": mt["F1"],
                    "Test_ROCAUC": mt["ROC_AUC"],
                    "Test_PRAUC": mt["PR_AUC"],
                }
            )
    temporal_df = pd.DataFrame(temporal_rows)
    temporal_df.to_csv(OUTPUT_DIR / "stage09_temporal_ablation.csv", index=False, encoding="utf-8-sig")

    # Component Ablation (berbasis model terbaik)
    fin_cols = {"Tuition fees up to date", "Debtor", "Scholarship holder"}
    macro_cols = {"Unemployment rate", "Inflation rate", "GDP"}
    comp_ablation_specs = [
        ("Full Tuned Model (Lengkap)", input_cols, True, True),
        ("Tanpa 12 Fitur Rekayasa Domain", input_cols, False, True),
        ("Tanpa OHE Fitur Nominal (Kode Mentah)", input_cols, True, False),
        ("Tanpa Fitur Finansial (SPP, Debtor, Beasiswa)", [c for c in input_cols if c not in fin_cols], True, True),
        ("Tanpa Fitur Makroekonomi (Unemp, Infl, GDP)", [c for c in input_cols if c not in macro_cols], True, True),
    ]
    comp_ablation_rows = []
    ref_val_auc, ref_val_pr, ref_test_auc = None, None, None
    for abl_name, abl_cols, u_fe, u_ohe in comp_ablation_specs:
        clf_clone = best_model.named_steps["classifier"].__class__(**best_xgb_params)
        p_abl = make_pipe(clf_clone, cols=abl_cols, use_fe=u_fe, encode_nom=u_ohe)
        p_abl.fit(X_train[abl_cols], y_train)
        mv = eval_all(y_val, p_abl.predict_proba(X_val[abl_cols])[:, 1])
        mt = eval_all(y_test, p_abl.predict_proba(X_test[abl_cols])[:, 1])
        if ref_val_auc is None:
            ref_val_auc, ref_val_pr, ref_test_auc = mv["ROC_AUC"], mv["PR_AUC"], mt["ROC_AUC"]
        comp_ablation_rows.append(
            {
                "Skenario_Ablasi": abl_name,
                "Val_F1": mv["F1"],
                "Val_ROCAUC": mv["ROC_AUC"],
                "Val_PRAUC": mv["PR_AUC"],
                "Delta_Val_ROCAUC": round(mv["ROC_AUC"] - ref_val_auc, 4),
                "Delta_Val_PRAUC": round(mv["PR_AUC"] - ref_val_pr, 4),
                "Test_F1": mt["F1"],
                "Test_ROCAUC": mt["ROC_AUC"],
                "Delta_Test_ROCAUC": round(mt["ROC_AUC"] - ref_test_auc, 4),
            }
        )
    comp_abl_df = pd.DataFrame(comp_ablation_rows)
    comp_abl_df.to_csv(OUTPUT_DIR / "stage09_component_ablation.csv", index=False, encoding="utf-8-sig")

    # ==================== 6. ROBUSTNESS ANALYSIS (NOISE, MISSINGNESS, MULTI-SEED) ====================
    print("=== [6/6] Menjalankan Robustness Analysis (Noise, Missing Values, Multi-Seed) ===", flush=True)
    rng = np.random.default_rng(RANDOM_STATE)

    # 6a. Injeksi derau Gaussian pada fitur numerik terproses (Validation Set)
    noise_levels = [0.0, 0.05, 0.10, 0.20, 0.30]
    noise_rows = []
    for mdl_nm, mdl_obj in [(best_model_name, best_model), ("Logistic Regression (Tuned)", best_lr)]:
        prep_m = mdl_obj.named_steps["preprocessor"]
        clf_m = mdl_obj.named_steps["classifier"]
        X_val_t = prep_m.transform(X_val)
        fnames_m = list(prep_m.named_steps["column_transform"].get_feature_names_out())
        num_idx = [i for i, f in enumerate(fnames_m) if f.startswith("num_")]
        for sigma in noise_levels:
            aucs, f1s = [], []
            for rep in range(5):
                X_noisy = X_val_t.copy()
                if sigma > 0:
                    X_noisy[:, num_idx] += rng.normal(0.0, sigma, size=(len(X_noisy), len(num_idx)))
                pr = clf_m.predict_proba(X_noisy)[:, 1]
                aucs.append(roc_auc_score(y_val, pr))
                f1s.append(f1_score(y_val, (pr >= 0.5).astype(int)))
            noise_rows.append(
                {
                    "Model": mdl_nm,
                    "Noise_Sigma": sigma,
                    "Val_ROCAUC_Mean": round(float(np.mean(aucs)), 4),
                    "Val_ROCAUC_Std": round(float(np.std(aucs)), 4),
                    "Val_F1_Mean": round(float(np.mean(f1s)), 4),
                }
            )
    noise_df = pd.DataFrame(noise_rows)

    # 6b. Stress test Missing Values acak pada data mentah Validation (0%, 5%, 10%, 20% sel hilang -> uji SimpleImputer)
    miss_rates = [0.0, 0.05, 0.10, 0.20]
    miss_rows = []
    for mdl_nm, mdl_obj in [(best_model_name, best_model), ("Logistic Regression (Tuned)", best_lr)]:
        for mr in miss_rates:
            aucs, f1s = [], []
            for rep in range(5):
                X_m = X_val.copy().astype(float)
                if mr > 0:
                    mask_m = rng.random(X_m.shape) < mr
                    X_m = X_m.mask(mask_m)
                pr = mdl_obj.predict_proba(X_m)[:, 1]
                aucs.append(roc_auc_score(y_val, pr))
                f1s.append(f1_score(y_val, (pr >= 0.5).astype(int)))
            miss_rows.append(
                {
                    "Model": mdl_nm,
                    "Missing_Rate_Pct": int(mr * 100),
                    "Val_ROCAUC_Mean": round(float(np.mean(aucs)), 4),
                    "Val_F1_Mean": round(float(np.mean(f1s)), 4),
                }
            )
    miss_df = pd.DataFrame(miss_rows)

    # 6c. Stabilitas Multi-Seed (5 seed pelatihan model terbaik)
    seed_rows = []
    for sd in [42, 7, 123, 2026, 999]:
        params_sd = dict(best_xgb_params)
        params_sd["random_state"] = sd
        p_sd = make_pipe(best_model.named_steps["classifier"].__class__(**params_sd))
        p_sd.fit(X_train, y_train)
        mv = eval_all(y_val, p_sd.predict_proba(X_val)[:, 1])
        mt = eval_all(y_test, p_sd.predict_proba(X_test)[:, 1])
        seed_rows.append({"Seed": sd, "Val_ROCAUC": mv["ROC_AUC"], "Val_F1": mv["F1"], "Test_ROCAUC": mt["ROC_AUC"], "Test_F1": mt["F1"]})
    seed_df = pd.DataFrame(seed_rows)

    # Feature importance awal dari model terbaik
    prep_best = best_model.named_steps["preprocessor"]
    clf_best = best_model.named_steps["classifier"]
    fnames_best = [f.split("__", 1)[-1] for f in prep_best.named_steps["column_transform"].get_feature_names_out()]
    if hasattr(clf_best, "feature_importances_"):
        imp_vals = clf_best.feature_importances_
    else:
        imp_vals = np.abs(clf_best.coef_[0])
    imp_df = pd.DataFrame({"Fitur": fnames_best, "Importance": imp_vals}).sort_values("Importance", ascending=False).reset_index(drop=True)
    imp_df.to_csv(OUTPUT_DIR / "stage09_best_model_feature_importance.csv", index=False, encoding="utf-8-sig")

    # ==================== SIMPAN MODEL FINAL & ARTEFAK KLUSTER UNTUK TAHAP 10–12 ====================
    best_model_path = MODELS_DIR / "best_model_stage09.joblib"
    lr_model_path = MODELS_DIR / "tuned_lr_stage09.joblib"
    joblib.dump(best_model, best_model_path)
    joblib.dump(best_lr, lr_model_path)

    # Simpan juga modul klasterisasi persona K-Means (K=4, fit hanya pada Train) untuk Dashboard Tahap 11
    fe_train = best_model.named_steps["preprocessor"].named_steps["feature_engineering"].transform(X_train)
    sc_prof = StandardScaler().fit(fe_train[PROFILE_FEATURES].values.astype(np.float64))
    km_prof = KMeans(n_clusters=4, n_init=30, random_state=RANDOM_STATE).fit(sc_prof.transform(fe_train[PROFILE_FEATURES].values.astype(np.float64)))
    raw_lbls = km_prof.labels_
    order_c = pd.DataFrame({"c": raw_lbls, "y": y_train}).groupby("c")["y"].mean().sort_values(ascending=False).index.tolist()
    persona_bundle = {
        "profile_features": PROFILE_FEATURES,
        "scaler": sc_prof,
        "kmeans": km_prof,
        "cluster_remap": {int(old): int(new) for new, old in enumerate(order_c)},
        "persona_names": {
            0: "C1 — Risiko Kritis Ganda (Finansial & Kemerosotan Sem. 2)",
            1: "C2 — Kolaps Akademik Akut Sejak Semester 1",
            2: "C3 — Mahasiswa Dewasa Berprestasi Stabil",
            3: "C4 — Mayoritas Stabil & Berisiko Rendah",
        },
    }
    joblib.dump(persona_bundle, MODELS_DIR / "kmeans_persona_stage08.joblib")

    model_size_kb = round(best_model_path.stat().st_size / 1024.0, 2)
    metadata = {
        "best_model_name": best_model_name,
        "best_params": json.loads(tuning_df.loc[0, "Best_Params"]),
        "default_threshold": 0.50,
        "f1_optimal_threshold_val": round(th_f1_opt, 3),
        "early_warning_threshold_val": round(th_early_warn, 3),
        "f2_optimal_threshold_val": round(th_f2_opt, 3),
        "model_file": str(best_model_path),
        "model_size_kb": model_size_kb,
        "cv5_roc_auc": float(tuning_df.loc[0, "CV5_ROCAUC_After"]),
        "val_roc_auc": float(tuning_df.loc[0, "Val_ROCAUC_After"]),
        "test_roc_auc": float(tuning_df.loc[0, "Test_ROCAUC_After"]),
        "input_columns": input_cols,
    }
    (MODELS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    # ==================== VISUALISASI ILMIAH (4 GAMBAR) ====================
    sns.set_theme(style="whitegrid", font_scale=0.92)

    # GAMBAR 1: Hasil Tuning (Before vs After) & Learning Curves Bias-Variance
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.5), dpi=180, gridspec_kw={"width_ratios": [1.0, 1.25]})

    x_t = np.arange(len(tuning_df))
    w_t = 0.35
    b_bef = axes[0].bar(x_t - w_t / 2, tuning_df["CV5_ROCAUC_Before"], width=w_t, color="#90CAF9", edgecolor="#1565C0", label="Sebelum Tuning (Tahap 7)")
    b_aft = axes[0].bar(x_t + w_t / 2, tuning_df["CV5_ROCAUC_After"], width=w_t, color="#1565C0", edgecolor="#0D47A1", label="Sesudah Tuning (Tahap 9)")
    axes[0].set_xticks(x_t)
    axes[0].set_xticklabels([m.replace(" (Tuned)", "") for m in tuning_df["Model"]], rotation=18, ha="right", fontsize=8.5)
    axes[0].set_ylim(0.905, 0.945)
    axes[0].set_ylabel("5-Fold Stratified CV ROC-AUC")
    axes[0].set_title("Dampak Hyperparameter Tuning & Regularisasi (CV5)", fontweight="bold", pad=8)
    axes[0].legend(loc="lower right", fontsize=8.2, frameon=True)
    for b in list(b_bef) + list(b_aft):
        hv = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, hv + 0.0008, f"{hv:.4f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    lc_styles = [
        (best_model_name, "#C62828"),
        ("Logistic Regression (Tuned)", "#1565C0"),
        ("Random Forest (Tuned)", "#2E7D32"),
    ]
    for nm_lc, clr_lc in lc_styles:
        d = lc_results[nm_lc]
        axes[1].plot(d["train_sizes"], d["train_mean"], linestyle="--", marker="o", markersize=4.5, color=clr_lc, alpha=0.65, label=f"{nm_lc.replace(' (Tuned)','')} — Train")
        axes[1].plot(d["train_sizes"], d["cv_mean"], linestyle="-", marker="s", markersize=6.0, linewidth=2.2, color=clr_lc, label=f"{nm_lc.replace(' (Tuned)','')} — CV5")
        axes[1].fill_between(
            d["train_sizes"],
            np.array(d["cv_mean"]) - np.array(d["cv_std"]),
            np.array(d["cv_mean"]) + np.array(d["cv_std"]),
            color=clr_lc,
            alpha=0.10,
        )
    axes[1].set_xlabel("Jumlah Observasi Data Latih (N)")
    axes[1].set_ylabel("Skor ROC-AUC (5-Fold CV)")
    axes[1].set_ylim(0.875, 1.005)
    axes[1].set_title("Learning Curves & Analisis Bias-Variance (Model Teroptimasi)", fontweight="bold", pad=8)
    axes[1].legend(loc="lower right", ncol=2, fontsize=7.6, frameon=True)

    fig.suptitle(
        "Evaluasi Hyperparameter Tuning, Regularisasi, dan Learning Curves (Bias-Variance)",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig1_path = FIG_DIR / "fig09_1_tuning_dan_learning_curves.png"
    fig.savefig(fig1_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # GAMBAR 2: Threshold Tuning (Val), Confusion Matrix (Test @ t_opt), & Sensitivitas Sub-Kelompok Enrolled
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.0), dpi=180, gridspec_kw={"width_ratios": [1.2, 0.9, 1.1]})

    axes[0].plot(th_df["Threshold"], th_df["Precision"], color="#1565C0", linewidth=2.0, label="Precision")
    axes[0].plot(th_df["Threshold"], th_df["Recall"], color="#C62828", linewidth=2.0, label="Recall")
    axes[0].plot(th_df["Threshold"], th_df["F1"], color="#2E7D32", linewidth=2.2, label="F1-Score")
    axes[0].plot(th_df["Threshold"], th_df["F2"], color="#E65100", linestyle="--", linewidth=1.8, label="F2-Score (2× Recall)")
    axes[0].axvline(0.50, color="#555555", linestyle=":", linewidth=1.3, label="Baku (0,50)")
    axes[0].axvline(th_early_warn, color="#8E0000", linestyle="--", linewidth=1.6, label=f"Peringatan Dini ({th_early_warn:.2f})")
    axes[0].set_xlabel("Ambang Keputusan Probabilitas (Threshold)")
    axes[0].set_ylabel("Skor Metrik (Validation Set)")
    axes[0].set_ylim(0.40, 1.02)
    axes[0].set_title("Optimasi Ambang Berbasis Biaya (Val Set)", fontweight="bold", pad=8)
    axes[0].legend(loc="lower left", fontsize=7.2, frameon=True)

    cm_opt = confusion_matrix(y_test, (p_test_best >= th_early_warn).astype(int))
    sns.heatmap(
        cm_opt,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Pred: Non-DO (0)", "Pred: Dropout (1)"],
        yticklabels=["Aktual: Non-DO (0)", "Aktual: Dropout (1)"],
        annot_kws={"size": 12, "weight": "bold"},
        ax=axes[1],
    )
    axes[1].set_title(f"Confusion Matrix Test (t = {th_early_warn:.2f})", fontweight="bold", pad=8)

    order_3c = ["Graduate", "Enrolled", "Dropout"]
    pal_3c = {"Graduate": "#2E7D32", "Enrolled": "#EF6C00", "Dropout": "#C62828"}
    sns.boxplot(
        data=err_df,
        x="Target_3class",
        y="prob_dropout",
        order=order_3c,
        hue="Target_3class",
        palette=pal_3c,
        legend=False,
        width=0.52,
        ax=axes[2],
    )
    axes[2].axhline(0.50, color="#555555", linestyle=":", linewidth=1.2, label="t = 0,50")
    axes[2].axhline(th_early_warn, color="#8E0000", linestyle="--", linewidth=1.4, label=f"t = {th_early_warn:.2f}")
    axes[2].set_xlabel("Kategori Target Asli (Test Set, n = 664)")
    axes[2].set_ylabel("Probabilitas Prediksi Risiko Dropout")
    axes[2].set_title("Sensitivitas Probabilitas Sub-Kelompok 'Enrolled'", fontweight="bold", pad=8)
    axes[2].legend(loc="upper left", fontsize=8.0, frameon=True)

    fig.suptitle(
        f"Optimasi Ambang Keputusan, Error Analysis, dan Profil Sub-Kelompok Transisi ({best_model_name})",
        fontsize=11.8,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig2_path = FIG_DIR / "fig09_2_threshold_dan_error_analysis.png"
    fig.savefig(fig2_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # GAMBAR 3: Early-Stage Temporal Ablation (T0 vs T1 vs T2) & Component Ablation
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.4), dpi=180, gridspec_kw={"width_ratios": [1.1, 1.2]})

    t_sub = temporal_df[temporal_df["Model"] == best_model_name].reset_index(drop=True)
    x_tm = np.arange(len(t_sub))
    for col_m, lbl_m, clr_m, mk_m in [
        ("Val_ROCAUC", "Val ROC-AUC", "#1565C0", "o"),
        ("Val_PRAUC", "Val PR-AUC", "#2E7D32", "s"),
        ("Val_F1", "Val F1-Score", "#E65100", "^"),
        ("Test_ROCAUC", "Test ROC-AUC", "#6A1B9A", "D"),
    ]:
        ys = t_sub[col_m].values
        axes[0].plot(x_tm, ys, marker=mk_m, linewidth=2.2, markersize=7, color=clr_m, label=lbl_m)
        for xi, yi in zip(x_tm, ys):
            off = 0.014 if col_m in ("Test_ROCAUC", "Val_ROCAUC") else -0.022
            axes[0].text(xi, yi + off, f"{yi:.3f}", ha="center", va="center", fontsize=8.0, color=clr_m, fontweight="bold")
    axes[0].set_xticks(x_tm)
    axes[0].set_xticklabels(["T0: Pra-Kuliah\n(24 fitur)", "T1: +Semester 1\n(30 fitur)", "T2: +Semester 2\n(36 fitur)"], fontsize=8.8)
    axes[0].set_ylabel("Skor Evaluasi")
    axes[0].set_ylim(0.50, 0.98)
    axes[0].set_title(f"Early-Stage Temporal Ablation ({best_model_name})", fontweight="bold", pad=8)
    axes[0].legend(loc="lower right", fontsize=8.0, frameon=True)

    # Panel kanan: Component Ablation (Perubahan Val ROC-AUC & Val PR-AUC terhadap Full Model)
    abl_plot = comp_abl_df.iloc[1:].copy()
    y_a = np.arange(len(abl_plot))
    h_a = 0.35
    b_auc = axes[1].barh(y_a - h_a / 2, abl_plot["Delta_Val_ROCAUC"], height=h_a, color="#1565C0", label="Δ Val ROC-AUC")
    b_pr = axes[1].barh(y_a + h_a / 2, abl_plot["Delta_Val_PRAUC"], height=h_a, color="#C62828", label="Δ Val PR-AUC")
    axes[1].axvline(0, color="#222222", linewidth=1.0)
    axes[1].set_yticks(y_a)
    axes[1].set_yticklabels(abl_plot["Skenario_Ablasi"], fontsize=8.5)
    axes[1].invert_yaxis()
    min_d = min(abl_plot["Delta_Val_ROCAUC"].min(), abl_plot["Delta_Val_PRAUC"].min())
    max_d = max(abl_plot["Delta_Val_ROCAUC"].max(), abl_plot["Delta_Val_PRAUC"].max(), 0.005)
    axes[1].set_xlim(min_d - 0.015, max_d + 0.015)
    axes[1].set_xlabel("Perubahan Skor dibanding Model Lengkap (Negatif = Komponen Penting)")
    axes[1].set_title("Component Ablation Study pada Validation Set", fontweight="bold", pad=8)
    axes[1].legend(loc="lower left", fontsize=8.2, frameon=True)
    for b in list(b_auc) + list(b_pr):
        wv = b.get_width()
        ha_align = "right" if wv < 0 else "left"
        dx = -0.0012 if wv < 0 else 0.0012
        axes[1].text(wv + dx, b.get_y() + b.get_height() / 2, f"{wv:+.4f}", va="center", ha=ha_align, fontsize=7.6, fontweight="bold")

    fig.suptitle(
        "Ablation Study Ganda: Seberapa Dini Dropout Dapat Diprediksi & Kontribusi Tiap Komponen",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig3_path = FIG_DIR / "fig09_3_ablation_temporal_dan_komponen.png"
    fig.savefig(fig3_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # GAMBAR 4: Robustness Analysis (Gaussian Noise & Missing Input Stress)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=180)
    for mdl_nm, clr_r, mk_r in [(best_model_name, "#C62828", "o"), ("Logistic Regression (Tuned)", "#1565C0", "s")]:
        sub_n = noise_df[noise_df["Model"] == mdl_nm]
        axes[0].plot(sub_n["Noise_Sigma"], sub_n["Val_ROCAUC_Mean"], marker=mk_r, linewidth=2.2, color=clr_r, label=mdl_nm)
        for xi, yi in zip(sub_n["Noise_Sigma"], sub_n["Val_ROCAUC_Mean"]):
            off = 0.004 if mdl_nm == best_model_name else -0.006
            axes[0].text(xi, yi + off, f"{yi:.3f}", ha="center", fontsize=8.0, color=clr_r, fontweight="bold")

        sub_m = miss_df[miss_df["Model"] == mdl_nm]
        axes[1].plot(sub_m["Missing_Rate_Pct"], sub_m["Val_ROCAUC_Mean"], marker=mk_r, linewidth=2.2, color=clr_r, label=mdl_nm)
        for xi, yi in zip(sub_m["Missing_Rate_Pct"], sub_m["Val_ROCAUC_Mean"]):
            off = 0.004 if mdl_nm == best_model_name else -0.006
            axes[1].text(xi, yi + off, f"{yi:.3f}", ha="center", fontsize=8.0, color=clr_r, fontweight="bold")

    axes[0].set_xlabel("Simpangan Baku Derau Gaussian (σ pada Fitur Terstandardisasi)")
    axes[0].set_ylabel("Validation ROC-AUC (Rata-rata 5 Ulangan)")
    axes[0].set_ylim(0.84, 0.92)
    axes[0].set_title("Ketahanan terhadap Derau Pengukuran (Gaussian Noise)", fontweight="bold", pad=8)
    axes[0].legend(loc="lower left", fontsize=8.2, frameon=True)

    axes[1].set_xlabel("Persentase Nilai Hilang Acak pada Data Mentah (%)")
    axes[1].set_ylabel("Validation ROC-AUC (Rata-rata 5 Ulangan)")
    axes[1].set_ylim(0.84, 0.92)
    axes[1].set_title("Ketahanan Pipeline Imputasi terhadap Missing Values Acak", fontweight="bold", pad=8)
    axes[1].legend(loc="lower left", fontsize=8.2, frameon=True)

    fig.suptitle(
        "Uji Ketahanan (Robustness Analysis) Model Teroptimasi terhadap Gangguan Data",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig4_path = FIG_DIR / "fig09_4_robustness_dan_efisiensi.png"
    fig.savefig(fig4_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "best_model_selected": best_model_name,
        "model_metadata": metadata,
        "tuning_results": tuning_rows,
        "threshold_comparison": threshold_comparison,
        "learning_curves": lc_results,
        "error_analysis": error_analysis,
        "temporal_ablation": temporal_rows,
        "component_ablation": comp_ablation_rows,
        "robustness_gaussian_noise": noise_rows,
        "robustness_missing_values": miss_rows,
        "robustness_multiseed": {
            "per_seed": seed_rows,
            "val_roc_auc_mean_std": f"{seed_df['Val_ROCAUC'].mean():.4f} ± {seed_df['Val_ROCAUC'].std():.4f}",
            "test_roc_auc_mean_std": f"{seed_df['Test_ROCAUC'].mean():.4f} ± {seed_df['Test_ROCAUC'].std():.4f}",
        },
        "top_10_feature_importance": imp_df.head(10).to_dict(orient="records"),
        "artifacts": {
            "best_model_joblib": str(best_model_path),
            "tuned_lr_joblib": str(lr_model_path),
            "kmeans_persona_joblib": str(MODELS_DIR / "kmeans_persona_stage08.joblib"),
            "figures": [str(fig1_path), str(fig2_path), str(fig3_path), str(fig4_path)],
        },
    }
    (OUTPUT_DIR / "stage09_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== TAHAP 9 SELESAI ===")
    print("Ringkasan Threshold Comparison:")
    print(th_comp_df[["Strategi_Ambang", "Val_Recall", "Val_F1", "Test_Acc", "Test_Precision", "Test_Recall", "Test_F1", "Test_FN", "Test_FP"]].to_string(index=False))
    print("\nRingkasan Temporal Ablation (T0 vs T1 vs T2):")
    print(temporal_df[["Fase_Waktu", "Model", "Val_Recall", "Val_F1", "Val_ROCAUC", "Val_PRAUC", "Test_ROCAUC"]].to_string(index=False))
    print("\nRingkasan Component Ablation:")
    print(comp_abl_df.to_string(index=False))
    print("\nRingkasan Sensitivitas Sub-Kelompok Enrolled (Test Set):")
    print(json.dumps(error_analysis, indent=2))
    print("\nStabilitas Multi-Seed:", summary["robustness_multiseed"]["val_roc_auc_mean_std"], "| Test:", summary["robustness_multiseed"]["test_roc_auc_mean_std"])


if __name__ == "__main__":
    main()
