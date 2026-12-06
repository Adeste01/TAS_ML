"""Halaman 4 — Modelling: Komparasi 9 Model Supervised, Tuning, Integrasi Unsupervised, & Verifikasi NumPy."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app_utils import get_figure_path, load_csv_output, load_json_output

st.caption(
    "Evaluasi komparatif 9 model supervised bebas kebocoran data (Tahap 7), optimasi hyperparameter (Tahap 9), "
    "integrasi klaster & reduksi dimensi (Tahap 8), serta verifikasi matematis NumPy mandiri (Tahap 6)."
)

df_sup = load_csv_output("stage07_supervised_results.csv")
df_tune = load_csv_output("stage09_tuning_results.csv")
df_integ = load_csv_output("stage08_integration_comparison.csv")
s06 = load_json_output("stage06_summary.json")

tab_sup, tab_tune, tab_integ, tab_math = st.tabs(
    [
        "Komparasi 9 Model Supervised",
        "Optimasi Hyperparameter (Tahap 9)",
        "Integrasi K-Means, PCA & L1 (Tahap 8)",
        "Verifikasi Matematis NumPy (Tahap 6)",
    ]
)

with tab_sup:
    st.subheader("Eksperimen 9 Algoritma Supervised dalam Pipeline 5-Fold Stratified CV")
    metric_map = {
        "CV5 ROC-AUC (Seleksi Utama)": "CV5_ROCAUC_Mean",
        "CV5 F1-Score": "CV5_F1_Mean",
        "CV5 PR-AUC": "CV5_PRAUC_Mean",
        "Validation ROC-AUC": "Val_ROCAUC",
        "Validation F1-Score": "Val_F1",
        "Test ROC-AUC": "Test_ROCAUC",
        "Test F1-Score": "Test_F1",
        "Waktu Latih (Detik)": "Waktu_Latih_Detik",
    }
    sel_metric_label = st.selectbox("Pilih Metrik Perbandingan", options=list(metric_map.keys()))
    sel_col = metric_map[sel_metric_label]

    df_plot = df_sup.sort_values(sel_col, ascending=(sel_col == "Waktu_Latih_Detik")).copy()
    chart_sup = (
        alt.Chart(df_plot)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            y=alt.Y("Model:N", sort=df_plot["Model"].tolist(), title="Model Supervised"),
            x=alt.X(f"{sel_col}:Q", title=sel_metric_label),
            color=alt.condition(
                alt.datum.Model == "Gradient Boosting",
                alt.value("#1D4ED8"),
                alt.value("#64748B"),
            ),
            tooltip=[
                "Model",
                "CV5_ROCAUC_Mean",
                "CV5_F1_Mean",
                "Val_ROCAUC",
                "Val_F1",
                "Test_ROCAUC",
                "Test_F1",
                "Gap_Train_Val_F1",
                "Waktu_Latih_Detik",
            ],
        )
        .properties(height=340)
    )
    txt_sup = chart_sup.mark_text(align="left", dx=5, fontWeight="bold").encode(
        text=alt.Text(f"{sel_col}:Q", format=".4f" if sel_col != "Waktu_Latih_Detik" else ".3f"),
        color=alt.value("#0F172A"),
    )
    st.altair_chart(
        chart_sup + txt_sup,
        alt=f"Perbandingan 9 model supervised berdasarkan metrik {sel_metric_label}",
    )

    st.dataframe(
        df_sup[
            [
                "Model",
                "CV5_ROCAUC_Mean",
                "CV5_F1_Mean",
                "Val_ROCAUC",
                "Val_F1",
                "Test_ROCAUC",
                "Test_F1",
                "Gap_Train_Val_F1",
                "Waktu_Latih_Detik",
            ]
        ],
        hide_index=True,
        column_config={
            "CV5_ROCAUC_Mean": st.column_config.ProgressColumn("CV5 ROC-AUC", min_value=0.5, max_value=1.0, format="%.4f"),
            "CV5_F1_Mean": st.column_config.ProgressColumn("CV5 F1", min_value=0.0, max_value=1.0, format="%.4f"),
            "Val_ROCAUC": st.column_config.NumberColumn("Val AUC", format="%.4f"),
            "Val_F1": st.column_config.NumberColumn("Val F1", format="%.4f"),
            "Test_ROCAUC": st.column_config.NumberColumn("Test AUC", format="%.4f"),
            "Test_F1": st.column_config.NumberColumn("Test F1", format="%.4f"),
            "Gap_Train_Val_F1": st.column_config.NumberColumn("Gap Tr-Val F1", format="%.4f"),
            "Waktu_Latih_Detik": st.column_config.NumberColumn("Latih (s)", format="%.3f"),
        },
        alt="Tabel hasil lengkap sembilan model supervised pada evaluasi CV5, Validation, dan Test",
    )

with tab_tune:
    st.subheader("Hasil Tuning 4 Kandidat Terbaik (Randomized/Grid Search 5-Fold CV)")
    st.markdown(
        "**Justifikasi Pemilihan Model Utama:** **Gradient Boosting (Tuned)** (`n_estimators=220, lr=0,05, "
        "max_depth=4, min_samples_leaf=5, subsample=0,8`) dipilih sebagai model produksi utama karena mencapai "
        "**CV5 ROC-AUC tertinggi (0,9289 ± 0,0073)**, **Val F1 tertinggi (0,7631)**, **Test F1 tertinggi (0,8309)**, "
        "dan inferensi paling cepat (**33,58 ms**). Sementara **Logistic Regression ElasticNet (Tuned)** dipertahankan "
        "sebagai model pembanding transparan dengan kesenjangan bias–varians terkecil (`Gap = 0,0632`) dan "
        "`Test ROC-AUC 0,9401`."
    )

    df_melt = df_tune.melt(
        id_vars="Model",
        value_vars=["CV5_ROCAUC_Before", "CV5_ROCAUC_After", "Val_ROCAUC_After", "Test_ROCAUC_After"],
        var_name="Metrik",
        value_name="Skor",
    )
    chart_tune = (
        alt.Chart(df_melt)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Model:N", title="Kandidat Model"),
            y=alt.Y("Skor:Q", title="ROC-AUC", scale=alt.Scale(domain=[0.88, 0.95])),
            color=alt.Color("Metrik:N", title="Fase Evaluasi"),
            xOffset="Metrik:N",
            tooltip=["Model", "Metrik", "Skor"],
        )
        .properties(height=320)
    )
    st.altair_chart(
        chart_tune,
        alt="Perbandingan ROC-AUC sebelum dan sesudah tuning untuk empat model kandidat terbaik",
    )

    st.dataframe(
        df_tune[
            [
                "Model",
                "CV5_ROCAUC_Before",
                "CV5_ROCAUC_After",
                "Delta_CV5_ROCAUC",
                "Val_F1_After",
                "Test_Acc_After",
                "Test_F1_After",
                "Test_ROCAUC_After",
                "Gap_Train_Val_F1",
                "Pred_Single_ms",
            ]
        ],
        hide_index=True,
        alt="Tabel ringkasan hasil optimasi hyperparameter empat kandidat model terbaik",
    )

with tab_integ:
    st.subheader("Evaluasi Pendekatan Hibrida: Klaster K-Means, Reduksi Dimensi PCA, dan Seleksi L1")
    algo_sel = st.segmented_control(
        "Filter Algoritma",
        options=["Semua", "XGBoost", "Logistic Regression", "k-Nearest Neighbors"],
        default="Semua",
        selection_mode="single",
    )
    df_iv = df_integ if (not algo_sel or algo_sel == "Semua") else df_integ[df_integ["Algoritma"] == algo_sel]

    chart_int = (
        alt.Chart(df_iv)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Rezim:N", title="Rezim Representasi Fitur", axis=alt.Axis(labelAngle=-20)),
            y=alt.Y("CV5_F1_Mean:Q", title="CV5 F1-Score", scale=alt.Scale(domain=[0.70, 0.82])),
            color=alt.Color("Algoritma:N", title="Algoritma"),
            xOffset="Algoritma:N",
            tooltip=["Algoritma", "Rezim", "Dimensi_Masuk", "CV5_F1_Mean", "CV5_ROCAUC_Mean", "Val_F1", "Test_ROCAUC"],
        )
        .properties(height=340)
    )
    st.altair_chart(
        chart_int,
        alt="Perbandingan CV5 F1-Score lintas enam rezim representasi fitur termasuk K-Means, PCA, dan seleksi L1",
    )

    st.info(
        "**Temuan Eksperimental Kritis:** (1) Reduksi dimensi **PCA** (29 PC / 90% dan 46 PC / 95% varians) "
        "menurunkan CV5 F1 XGBoost hingga `-0,0338` karena kombinasi linear mengaburkan batas ambang tegas fitur domain; "
        "(2) **Seleksi Fitur Embedded L1** (~41 fitur) menyelamatkan algoritma berbasis jarak **k-NN** (`+0,0313` CV5 F1) "
        "sekaligus menaikkan Val F1 Logistic Regression (`0,7443 → 0,7576`); (3) Penambahan fitur klaster K-Means membantu "
        "k-NN namun peran utamanya paling bernilai pada **segmentasi persona kebijakan (`C1`–`C4`)**.",
        icon=":material/insights:",
    )

with tab_math:
    st.subheader("Verifikasi Implementasi Matematis Logistic Regression dari Nol (NumPy) vs Scikit-Learn")
    align = s06["parameter_alignment_C1"]
    gchk = s06["gradient_check_finite_difference"]

    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Galat Finite-Diff Gradien (w)", f"{gchk['max_abs_error_w']:.2e}", "Ambang < 1e-7 (LOLOS)", border=True)
    mc2.metric("Korelasi Pearson Bobot (w)", f"{align['weight_pearson_r']:.8f}", "129 fitur terproses", border=True)
    mc3.metric("Selisih Objektif Train", f"{align['abs_objective_diff']:.2e}", "J(w,b) identik", border=True)
    mc4.metric("Kesepakatan Prediksi Val", f"{align['pred_agreement_val_pct']:.2f}%", "664/664 baris identik", border=True)

    fcol1, fcol2 = st.columns(2)
    f6_1 = get_figure_path("fig06_1_konvergensi_dan_verifikasi_numpy.png")
    f6_2 = get_figure_path("fig06_2_analisis_regularisasi_l2_numpy.png")
    if f6_1.exists():
        fcol1.image(
            str(f6_1),
            caption="Konvergensi fungsi objektif & keselarasan bobot NumPy vs Scikit-Learn.",
            alt="Grafik konvergensi penurunan fungsi objektif dan scatter plot keselarasan bobot NumPy melawan Scikit-Learn",
        )
    if f6_2.exists():
        fcol2.image(
            str(f6_2),
            caption="Studi dampak kekuatan regularisasi L2 (C = 0,001 hingga 100).",
            alt="Grafik dampak parameter regularisasi L2 terhadap performa validasi dan norma vektor bobot",
        )
