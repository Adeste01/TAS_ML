"""Halaman 5 — Evaluation: Ambang Keputusan, Error Analysis, Ablasi Temporal, XAI SHAP & Ketahanan."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app_utils import get_figure_path, load_csv_output, load_json_output

st.caption(
    "Evaluasi mendalam model final (Gradient Boosting Tuned): kalibrasi ambang keputusan cost-sensitive, "
    "analisis kesalahan sub-kelompok Enrolled, studi ablasi temporal T0–T2, Explainable AI (TreeSHAP), dan ketahanan."
)

df_th_curve = load_csv_output("stage09_threshold_curve_val.csv")
df_th_comp = load_csv_output("stage09_threshold_comparison.csv")
df_temp = load_csv_output("stage09_temporal_ablation.csv")
df_comp = load_csv_output("stage09_component_ablation.csv")
df_global_xai = load_csv_output("stage10_global_interpretability.csv")
df_zones = load_csv_output("stage10_risk_zones_test.csv")
s09 = load_json_output("stage09_summary.json")
s10 = load_json_output("stage10_summary.json")

tab_thresh, tab_ablation, tab_xai, tab_robust = st.tabs(
    [
        "Ambang Keputusan & Analisis Kesalahan",
        "Ablasi Temporal (T0–T2) & Komponen",
        "Explainable AI (SHAP & Kalibrasi)",
        "Learning Curves & Ketahanan",
    ]
)

with tab_thresh:
    st.subheader("Simulasi Trade-off Ambang Keputusan pada Validation Set")
    sel_th = st.slider(
        "Geser Ambang Keputusan Probabilitas (t)",
        min_value=float(df_th_curve["Threshold"].min()),
        max_value=float(df_th_curve["Threshold"].max()),
        value=0.24,
        step=0.01,
        help="Ambang t = 0,24 merupakan strategi peringatan dini cost-sensitive terkalibrasi pada Validation Set.",
    )
    nearest_idx = (df_th_curve["Threshold"] - sel_th).abs().idxmin()
    row_th = df_th_curve.loc[nearest_idx]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Val Precision", f"{row_th['Precision'] * 100:.2f}%", border=True)
    m2.metric("Val Recall (Deteksi DO)", f"{row_th['Recall'] * 100:.2f}%", border=True)
    m3.metric("Val F1-Score", f"{row_th['F1']:.4f}", border=True)
    m4.metric("Val F2-Score (Bobot Recall)", f"{row_th['F2']:.4f}", border=True)

    df_curve_melt = df_th_curve.melt(
        id_vars="Threshold",
        value_vars=["Precision", "Recall", "F1", "F2"],
        var_name="Metrik",
        value_name="Nilai",
    )
    line_th = (
        alt.Chart(df_curve_melt)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X("Threshold:Q", title="Ambang Keputusan (t)"),
            y=alt.Y("Nilai:Q", title="Skor Metrik Validasi", scale=alt.Scale(domain=[0.5, 1.0])),
            color=alt.Color("Metrik:N", title="Metrik"),
            tooltip=["Threshold", "Metrik", "Nilai"],
        )
        .properties(height=320)
    )
    rule_th = (
        alt.Chart(pd.DataFrame({"t": [sel_th]}))
        .mark_rule(color="#DC2626", strokeDash=[5, 4], strokeWidth=2)
        .encode(x="t:Q")
    )
    st.altair_chart(
        line_th + rule_th,
        alt="Kurva trade-off Precision, Recall, F1, dan F2 terhadap ambang keputusan dengan garis penanda ambang aktif",
    )

    st.subheader("Perbandingan 4 Strategi Ambang pada Test Set Independen (n = 664)")
    st.dataframe(
        df_th_comp,
        hide_index=True,
        alt="Perbandingan metrik Test Set dan matriks kebingungan pada empat strategi ambang keputusan",
    )

    err_50 = s09["error_analysis"]["at_threshold_050"]
    err_24 = s09["error_analysis"]["at_threshold_early_warn"]
    ex_enr = s09["error_analysis"]["test_metrics_excluding_enrolled_at_050"]
    st.warning(
        f"**Temuan Analisis Kesalahan & Sensitivitas Sub-Kelompok `Enrolled`:**\n"
        f"- Menurunkan ambang dari `t = 0,50` ke `t = 0,24` memangkas **False Negative sebesar 40,5%** "
        f"(`{err_50['counts']['FN']} → {err_24['counts']['FN']}` kasus) dan menaikkan Test Recall ke **88,32%**.\n"
        f"- **{err_50['fp_from_enrolled_pct']:.2f}%** dari False Positive pada `t = 0,50` berasal dari mahasiswa "
        f"`Enrolled` yang masih berproses (bukan Graduate stabil). Jika sub-kelompok `Enrolled` dieksklusi, "
        f"Test ROC-AUC melonjak menjadi **{ex_enr['ROC_AUC']:.4f}** dan Precision menjadi **{ex_enr['Precision'] * 100:.2f}%**.\n"
        f"- **100% False Negative pada `t = 0,24`** (`n = {err_24['counts']['FN']}`) merupakan kasus *silent dropout* "
        f"(SPP 100% lancar, rata-rata nilai Sem. 2 `{err_24['fn_mean_grade_s2']:.2f}`), mengindikasikan faktor keluar "
        f"di luar data administratif (mis. pindah kampus, kesehatan, keluarga).",
        icon=":material/warning:",
    )

    with st.expander("Lihat Figur Confusion Matrix & Profil Probabilitas Sub-Kelompok (Tahap 9)"):
        f9_2 = get_figure_path("fig09_2_threshold_dan_error_analysis.png")
        if f9_2.exists():
            st.image(
                str(f9_2),
                caption="Analisis ambang keputusan, confusion matrix, dan profil probabilitas Graduate/Enrolled/Dropout.",
                alt="Visualisasi trade-off ambang, matriks kebingungan, dan distribusi probabilitas tiga kelas asli",
            )

with tab_ablation:
    st.subheader("Studi Ablasi Temporal (T0 Pra-Kuliah vs T1 Akhir Sem. 1 vs T2 Lengkap)")
    chart_temp = (
        alt.Chart(df_temp)
        .mark_line(point=alt.OverlayMarkDef(size=90), strokeWidth=3)
        .encode(
            x=alt.X(
                "Fase_Waktu:N",
                title="Fase Ketersediaan Data Akademik",
                sort=[
                    "T0: Pra-Kuliah (Pendaftaran Saja)",
                    "T1: Pra-Kuliah + Akhir Semester 1",
                    "T2: Lengkap (+ Akhir Semester 2)",
                ],
            ),
            y=alt.Y("Val_ROCAUC:Q", title="Validation ROC-AUC", scale=alt.Scale(domain=[0.75, 0.94])),
            color=alt.Color("Model:N", title="Model"),
            tooltip=["Fase_Waktu", "Model", "Fitur_Asli", "Val_ROCAUC", "Val_F1", "Test_ROCAUC", "Test_F1"],
        )
        .properties(height=330)
    )
    st.altair_chart(
        chart_temp,
        alt="Kurva peningkatan Validation ROC-AUC dari fase T0 Pra-Kuliah menuju T1 Akhir Semester 1 dan T2 Lengkap",
    )

    st.success(
        "**Jendela Emas Intervensi (Akhir Semester 1 — `T1`):** Penambahan hanya 6 fitur performa Semester 1 "
        "melonjakkan Validation ROC-AUC Gradient Boosting sebesar **+0,0892** (`0,7925 → 0,8817`) dan Test ROC-AUC "
        "menjadi **0,9234** (`0,9347` pada LR Tuned). Artinya, peringatan dini yang sangat andal sudah dapat "
        "dioperasikan sejak evaluasi akhir Semester 1 tanpa harus menunggu Semester 2 berakhir.",
        icon=":material/check_circle:",
    )

    st.subheader("Studi Ablasi Komponen Fitur (Kontribusi Marginal)")
    st.dataframe(
        df_comp,
        hide_index=True,
        alt="Tabel studi ablasi komponen yang menunjukkan penurunan performa saat kelompok fitur dihapus",
    )

    with st.expander("Lihat Figur Ablasi Temporal & Komponen Lengkap (Tahap 9)"):
        f9_3 = get_figure_path("fig09_3_ablation_temporal_dan_komponen.png")
        if f9_3.exists():
            st.image(
                str(f9_3),
                caption="Visualisasi ablasi temporal T0–T2 dan kontribusi komponen fitur.",
                alt="Grafik perbandingan studi ablasi temporal T0 T1 T2 dan dampak penghapusan komponen fitur",
            )

with tab_xai:
    st.subheader("Explainable AI: Triangulasi Kepentingan Fitur Global & TreeSHAP (Tahap 10)")
    xc1, xc2, xc3 = st.columns(3)
    xc1.metric("Nilai Dasar E[f(x)] (Log-Odds)", f"{s10['shap_base_value_log_odds']:.4f}", border=True)
    xc2.metric("Galat Aditivitas TreeSHAP", f"{s10['shap_max_additivity_error']:.2e}", "Eksak hingga presisi mesin", border=True)
    xc3.metric("Kalibrasi Test (GB Tuned)", f"ECE {s10['calibration_metrics']['Gradient Boosting (Tuned)']['Test_ECE']:.4f}", f"Brier {s10['calibration_metrics']['Gradient Boosting (Tuned)']['Test_Brier']:.4f}", border=True)

    top10_xai = df_global_xai.head(10).copy()
    chart_shap = (
        alt.Chart(top10_xai)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            y=alt.Y("Label_ID:N", sort="-x", title="Fitur (Top 10 Global Mean |SHAP|)"),
            x=alt.X("SHAP_Mean_Abs:Q", title="Rata-rata |SHAP| (Skala Log-Odds)"),
            color=alt.Color(
                "Fitur_Rekayasa_Baru:N",
                title="Fitur Rekayasa Domain?",
                scale=alt.Scale(domain=[True, False], range=["#1D4ED8", "#64748B"]),
            ),
            tooltip=["Label_ID", "SHAP_Mean_Abs", "Builtin_Importance", "Perm_ROCAUC_Drop_Mean", "Fitur_Rekayasa_Baru"],
        )
        .properties(height=340)
    )
    st.altair_chart(
        chart_shap,
        alt="Sepuluh fitur paling berpengaruh secara global menurut nilai rata-rata absolut TreeSHAP",
    )

    st.subheader("Validasi Kalibrasi 3 Zona Risiko pada Test Set (n = 664)")
    st.dataframe(
        df_zones,
        hide_index=True,
        alt="Tabel validasi zona risiko tiga tingkat yang membandingkan probabilitas prediksi dengan dropout aktual",
    )

    xai_figs = {
        "1. Triangulasi Global (Built-in vs Permutation vs SHAP)": "fig10_1_global_importance_perbandingan.png",
        "2. SHAP Beeswarm & Interaksi Non-Linear (Rasio Lulus x SPP)": "fig10_2_shap_beeswarm_dan_interaksi.png",
        "3. Penjelasan SHAP Lokal 4 Kasus Kontras (TP, TN, FP, FN)": "fig10_3_shap_lokal_4_kasus_error.png",
        "4. Reliability Diagram & Validasi 3 Zona Risiko": "fig10_4_kalibrasi_dan_zona_kepercayaan.png",
    }
    xai_sel = st.segmented_control(
        "Pilih Visualisasi XAI Tahap 10",
        options=list(xai_figs.keys()),
        default=list(xai_figs.keys())[1],
        selection_mode="single",
    )
    if xai_sel:
        p_xai = get_figure_path(xai_figs[xai_sel])
        if p_xai.exists():
            st.image(
                str(p_xai),
                caption=xai_sel,
                alt=f"Visualisasi Explainable AI Tahap 10: {xai_sel}",
            )

with tab_robust:
    st.subheader("Learning Curves & Pengujian Ketahanan (Noise, Missing Value & Multi-Seed)")
    rc1, rc2, rc3 = st.columns(3)
    rc1.metric("Stabilitas Multi-Seed (Test AUC)", s09["robustness_multiseed"]["test_roc_auc_mean_std"], "5 random seed independen", border=True)
    rc2.metric("Degradasi Noise σ = 0,30", "0,9000 → 0,8866", "Penurunan hanya -0,0134 AUC", border=True)
    rc3.metric("Degradasi Missing 20%", "0,9000 → 0,8624", "Pipeline imputer tetap stabil", border=True)

    fcol1, fcol2 = st.columns(2)
    f9_1 = get_figure_path("fig09_1_tuning_dan_learning_curves.png")
    f9_4 = get_figure_path("fig09_4_robustness_dan_efisiensi.png")
    if f9_1.exists():
        fcol1.image(
            str(f9_1),
            caption="Learning curves & perbandingan tuning (Tahap 9).",
            alt="Grafik kurva pembelajaran dan perbandingan performa sebelum serta sesudah optimasi hyperparameter",
        )
    if f9_4.exists():
        fcol2.image(
            str(f9_4),
            caption="Ketahanan terhadap derau Gaussian, nilai hilang, multi-seed, dan latensi inferensi.",
            alt="Grafik ketahanan model terhadap noise Gaussian, simulasi nilai hilang, kestabilan multi-seed, dan waktu inferensi",
        )
