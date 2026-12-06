"""Halaman 3 — Exploration: EDA Interaktif & Segmentasi Persona Unsupervised (K-Means K=4)."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app_utils import (
    get_figure_path,
    load_csv_output,
    load_dataset_bundle,
    load_json_output,
)

st.caption(
    "Eksplorasi pola risiko putus studi secara interaktif, temuan anomali struktural (Tahap 4), "
    "serta segmentasi profil akademik mahasiswa menggunakan K-Means K = 4 (Tahap 8)."
)

df_all, _ = load_dataset_bundle()
personas_df = load_csv_output("stage08_cluster_personas.csv")
kmeans_eval_df = load_csv_output("stage08_kmeans_evaluation.csv")
s08 = load_json_output("stage08_summary.json")

tab_interactive, tab_eda_figs, tab_clusters = st.tabs(
    [
        "Eksplorasi Interaktif Faktor Risiko",
        "Galeri Temuan EDA & Multikolinearitas",
        "Segmentasi Persona K-Means (K = 4)",
    ]
)

with tab_interactive:
    st.subheader("Profil Risiko Putus Studi Berdasarkan Faktor Kunci")
    factor_options = {
        "Ketepatan Pembayaran SPP (Tuition fees up to date)": ("Tuition fees up to date", {0: "Menunggak (0)", 1: "Lancar (1)"}),
        "Status Penunggak (Debtor)": ("Debtor", {0: "Bukan Penunggak (0)", 1: "Penunggak (1)"}),
        "Status Penerima Beasiswa (Scholarship holder)": ("Scholarship holder", {0: "Non-Beasiswa (0)", 1: "Penerima Beasiswa (1)"}),
        "Jenis Kelamin (Gender)": ("Gender", {0: "Perempuan (0)", 1: "Laki-laki (1)"}),
        "Jadwal Perkuliahan (Daytime/evening attendance)": ("Daytime/evening attendance", {0: "Kelas Malam (0)", 1: "Kelas Pagi/Siang (1)"}),
        "Mahasiswa Perantau (Displaced)": ("Displaced", {0: "Domisili Lokal (0)", 1: "Perantau (1)"}),
        "Kelompok Usia saat Masuk (Age at enrollment)": ("Age_Group", None),
        "Jumlah MK Lulus Semester 2": ("Approved_S2_Group", None),
    }

    chosen_label = st.selectbox("Pilih Faktor Risiko untuk Dianalisis", options=list(factor_options.keys()))
    col_key, label_map = factor_options[chosen_label]

    df_tmp = df_all.copy()
    if col_key == "Age_Group":
        df_tmp["Group"] = pd.cut(
            df_tmp["Age at enrollment"],
            bins=[16, 19, 22, 27, 35, 80],
            labels=["17–19 th", "20–22 th", "23–27 th", "28–35 th", "> 35 th"],
        ).astype(str)
    elif col_key == "Approved_S2_Group":
        df_tmp["Group"] = pd.cut(
            df_tmp["Curricular units 2nd sem (approved)"],
            bins=[-1, 0, 2, 4, 6, 30],
            labels=["0 MK Lulus", "1–2 MK", "3–4 MK", "5–6 MK", "≥ 7 MK"],
        ).astype(str)
    else:
        df_tmp["Group"] = df_tmp[col_key].map(label_map)

    grp = (
        df_tmp.groupby("Group", observed=False)
        .agg(
            Jumlah_Mahasiswa=("Target_Dropout", "size"),
            Jumlah_Dropout=("Target_Dropout", "sum"),
            Tingkat_Dropout_Pct=("Target_Dropout", lambda s: round(s.mean() * 100, 2)),
            Rata_Nilai_Sem2=("Curricular units 2nd sem (grade)", lambda s: round(s.mean(), 2)),
        )
        .reset_index()
    )

    c_chart, c_tbl = st.columns([3, 2])
    with c_chart:
        bar = (
            alt.Chart(grp)
            .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
            .encode(
                y=alt.Y("Group:N", title="Kategori Faktor", sort=None),
                x=alt.X("Tingkat_Dropout_Pct:Q", title="Tingkat Putus Studi (%)", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color(
                    "Tingkat_Dropout_Pct:Q",
                    title="Risiko (%)",
                    scale=alt.Scale(scheme="redyellowgreen", reverse=True, domain=[0, 100]),
                ),
                tooltip=["Group", "Jumlah_Mahasiswa", "Jumlah_Dropout", "Tingkat_Dropout_Pct", "Rata_Nilai_Sem2"],
            )
            .properties(height=320)
        )
        text = bar.mark_text(align="left", dx=5, fontWeight="bold").encode(
            text=alt.Text("Tingkat_Dropout_Pct:Q", format=".1f"),
            color=alt.value("#0F172A"),
        )
        st.altair_chart(
            bar + text,
            alt=f"Grafik batang horizontal persentase putus studi berdasarkan faktor {chosen_label}",
        )
    with c_tbl:
        st.dataframe(
            grp,
            hide_index=True,
            column_config={
                "Group": st.column_config.TextColumn("Kategori"),
                "Jumlah_Mahasiswa": st.column_config.NumberColumn("Total n", format="%d"),
                "Jumlah_Dropout": st.column_config.NumberColumn("Dropout", format="%d"),
                "Tingkat_Dropout_Pct": st.column_config.ProgressColumn(
                    "Dropout (%)", min_value=0, max_value=100, format="%.2f%%"
                ),
                "Rata_Nilai_Sem2": st.column_config.NumberColumn("Nilai S2", format="%.2f"),
            },
            alt=f"Tabel ringkasan jumlah mahasiswa dan tingkat putus studi per kategori {chosen_label}",
        )

    st.info(
        "**Temuan Kunci Domain (Tahap 4):** (1) Mahasiswa dengan **SPP menunggak (`0`)** memiliki tingkat "
        "putus studi **86,55%** dibanding **24,74%** pada SPP lancar; (2) Terjadi korespondensi **100%** antara "
        "`grade == 0` dan `approved == 0` (Semester 1: 718 mhs / 79,39% dropout; Semester 2: 870 mhs / 83,56% dropout); "
        "(3) Outlier IQR pada fitur akademik justru menyimpan **83,12% sinyal dropout**, sehingga penghapusan outlier "
        "secara naif dilarang keras.",
        icon=":material/insights:",
    )

with tab_eda_figs:
    st.subheader("Visualisasi Ilmiah Hasil Exploratory Data Analysis (Tahap 4)")
    eda_choices = {
        "1. Distribusi Fitur Utama (Graduate vs Enrolled vs Dropout)": "fig04_1_distribusi_fitur_utama.png",
        "2. Analisis Pola Outlier IQR & Sinyal Akademik": "fig04_2_analisis_outlier_iqr.png",
        "3. Matriks Korelasi & 11 Pasang Multikolinearitas": "fig04_3_korelasi_dan_multikolinearitas.png",
        "4. Tingkat Dropout menurut Faktor Domain & Finansial": "fig04_4_tingkat_dropout_domain.png",
    }
    eda_sel = st.segmented_control(
        "Pilih Visualisasi EDA",
        options=list(eda_choices.keys()),
        default=list(eda_choices.keys())[0],
        selection_mode="single",
    )
    if eda_sel:
        fig_path = get_figure_path(eda_choices[eda_sel])
        if fig_path.exists():
            st.image(
                str(fig_path),
                caption=eda_sel,
                alt=f"Visualisasi hasil EDA Tahap 4: {eda_sel}",
            )

with tab_clusters:
    st.subheader("Empat Persona Akademik Mahasiswa — K-Means Clustering (K = 4, Silhouette = 0,3357)")
    st.markdown(
        "Klasterisasi dilakukan **hanya pada data latih (`n = 3.096`)** menggunakan 19 fitur profil akademik–finansial "
        "terstandarisasi tanpa melibatkan label target (bebas *leakage*). Pilihan **K = 4** mempertahankan dataran tinggi "
        "kohesi (`Silhouette = 0,3357`, sebelum jatuh tajam ke `0,2200` pada `K = 5`) sekaligus memisahkan dua pola "
        "risiko tinggi yang membutuhkan kebijakan intervensi berbeda (`C1` vs `C2`)."
    )

    p_cols = st.columns(4)
    persona_meta = [
        ("C1 — Krisis Ganda", "80,15% Dropout", "n = 408 (13,18%) | SPP lancar hanya 57,6% & gagal S2 4,3 MK", "error"),
        ("C2 — Kolaps Sem. 1", "79,34% Dropout", "n = 518 (16,73%) | Pass rate S1 0,3% & S2 2,2% (nol lulus)", "error"),
        ("C3 — Dewasa Stabil", "21,47% Dropout", "n = 163 (5,26%) | Usia rata-rata 28,7 th, pass rate S2 89,2%", "warning"),
        ("C4 — Mayoritas Aman", "11,01% Dropout", "n = 2.007 (64,83%) | SPP lancar 98,1%, beasiswa 33,6%", "success"),
    ]
    for col, (title, rate, desc, kind) in zip(p_cols, persona_meta):
        with col:
            with st.container(border=True):
                st.markdown(f"**{title}**")
                getattr(st, kind)(f"**{rate}**")
                st.caption(desc)

    ch_col1, ch_col2 = st.columns(2)
    with ch_col1:
        c_bar = (
            alt.Chart(personas_df)
            .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
            .encode(
                x=alt.X("Klaster:N", title="Klaster Persona K-Means"),
                y=alt.Y("Dropout_Rate_Pct:Q", title="Tingkat Putus Studi Aktual (%)", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color(
                    "Klaster:N",
                    scale=alt.Scale(domain=["C1", "C2", "C3", "C4"], range=["#DC2626", "#EA580C", "#D97706", "#16A34A"]),
                    legend=None,
                ),
                tooltip=["Klaster", "Jumlah_n", "Dropout_Rate_Pct", "Pct_SPP_Lancar", "Mean_PassRate_S1", "Mean_PassRate_S2"],
            )
            .properties(height=300)
        )
        st.altair_chart(
            c_bar,
            alt="Perbandingan tingkat putus studi aktual pada empat klaster persona K-Means C1 hingga C4",
        )
    with ch_col2:
        sil_line = (
            alt.Chart(kmeans_eval_df)
            .mark_line(point=True, strokeWidth=2.5, color="#1D4ED8")
            .encode(
                x=alt.X("K:O", title="Jumlah Klaster (K)"),
                y=alt.Y("Silhouette_Score:Q", title="Silhouette Score (Train Set)", scale=alt.Scale(domain=[0.18, 0.42])),
                tooltip=["K", "Silhouette_Score", "Davies_Bouldin", "WCSS_Inertia"],
            )
            .properties(height=300)
        )
        st.altair_chart(
            sil_line,
            alt="Kurva Silhouette Score K-Means untuk K sama dengan 2 sampai 10 yang menunjukkan kestabilan hingga K sama dengan 4",
        )

    st.dataframe(
        personas_df,
        hide_index=True,
        alt="Tabel lengkap profil statistik empat klaster persona K-Means hasil Tahap 8",
    )

    with st.expander("Lihat Visualisasi Proyeksi PCA 2D & Dendrogram Ward (Tahap 8)"):
        f8_3 = get_figure_path("fig08_3_profil_klaster_dan_pca.png")
        if f8_3.exists():
            st.image(
                str(f8_3),
                caption="Profil 4 persona K-Means dan proyeksi ruang utama PCA 2D (Tahap 8).",
                alt="Visualisasi profil klaster K-Means C1 sampai C4 beserta proyeksi PCA dua dimensi",
            )
