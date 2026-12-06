"""Halaman 2 — Dataset: Provenans, Kamus Data, Pratinjau, dan Verifikasi Partisi."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app_utils import (
    get_figure_path,
    load_data_dictionary,
    load_dataset_bundle,
    load_json_output,
)

st.caption(
    "Sumber terbuka UCI Machine Learning Repository ID 697 — Predict Students' Dropout and Academic Success "
    "(Realinho et al., 2022, lisensi CC BY 4.0)"
)

df_all, splits = load_dataset_bundle()
data_dict = load_data_dictionary()
s03 = load_json_output("stage03_summary.json")

# KPI Kualitas Data
c1, c2, c3, c4 = st.columns(4)
c1.metric("Jumlah Observasi", f"{s03['dimensions']['n_rows']:,}".replace(",", "."), "4.424 mahasiswa unik", border=True)
c2.metric("Jumlah Fitur & Target", "36 + 1", "9 nominal, 8 biner, 19 numerik", border=True)
c3.metric("Nilai Hilang & Duplikat", "0 / 0", "Integritas 100% bersih", border=True)
c4.metric("Rasio Ketidakseimbangan", "2,11 : 1", "67,88% Non-DO vs 32,12% DO", delta_color="off", border=True)

tab_preview, tab_dict, tab_split = st.tabs(
    ["Pratinjau & Filter Data", "Kamus Data (37 Kolom)", "Distribusi Target & Audit Partisi 70/15/15"]
)

with tab_preview:
    st.subheader("Eksplorasi Tabel Data Mentah (Read-Only)")
    fcol1, fcol2 = st.columns(2)
    with fcol1:
        target_filter = st.segmented_control(
            "Filter Kelas Target Asli (3 Kelas)",
            options=["Semua", "Graduate", "Dropout", "Enrolled"],
            default="Semua",
            selection_mode="single",
        )
    with fcol2:
        split_filter = st.segmented_control(
            "Filter Partisi Stratifikasi",
            options=["Semua", "Train (70%)", "Validation (15%)", "Test (15%)"],
            default="Semua",
            selection_mode="single",
        )

    df_view = df_all.copy()
    if target_filter and target_filter != "Semua":
        df_view = df_view[df_view["Target_3Kelas"] == target_filter]
    if split_filter and split_filter != "Semua":
        df_view = df_view[df_view["Partisi"] == split_filter]

    key_cols = [
        "Partisi",
        "Target_3Kelas",
        "Target_Dropout",
        "Age at enrollment",
        "Gender",
        "Tuition fees up to date",
        "Debtor",
        "Scholarship holder",
        "Admission grade",
        "Curricular units 1st sem (enrolled)",
        "Curricular units 1st sem (approved)",
        "Curricular units 1st sem (grade)",
        "Curricular units 2nd sem (enrolled)",
        "Curricular units 2nd sem (approved)",
        "Curricular units 2nd sem (grade)",
        "Course",
    ]
    show_all_cols = st.toggle("Tampilkan seluruh 39 kolom (36 fitur + 3 label/partisi)", value=False)
    cols_to_show = list(df_view.columns) if show_all_cols else key_cols

    n_rows_show = st.slider("Jumlah baris pratinjau", min_value=10, max_value=200, value=30, step=10)
    st.caption(
        f"Menampilkan {min(n_rows_show, len(df_view))} dari **{len(df_view):,}** baris yang cocok "
        f"(proporsi Dropout pada seleksi ini: **{df_view['Target_Dropout'].mean() * 100:.2f}%**).".replace(",", ".")
    )
    st.dataframe(
        df_view[cols_to_show].head(n_rows_show),
        hide_index=True,
        alt="Tabel pratinjau observasi dataset mahasiswa UCI ID 697 sesuai filter kelas target dan partisi",
    )

with tab_dict:
    st.subheader("Kamus Data Lengkap (36 Fitur Prediktor + 1 Variabel Target)")
    dcol1, dcol2 = st.columns([2, 1])
    with dcol1:
        search_q = st.text_input(
            "Cari nama fitur atau deskripsi",
            placeholder="Contoh: Tuition, grade, Sem, Course, GDP...",
        )
    with dcol2:
        blok_opts = ["Semua Blok"] + sorted(data_dict["Blok_Fitur"].unique().tolist())
        selected_blok = st.selectbox("Filter Blok Fitur", options=blok_opts)

    dd_view = data_dict.copy()
    if selected_blok != "Semua Blok":
        dd_view = dd_view[dd_view["Blok_Fitur"] == selected_blok]
    if search_q.strip():
        q = search_q.strip().lower()
        mask = (
            dd_view["Nama_Kolom_Bersih"].str.lower().str.contains(q, na=False)
            | dd_view["Deskripsi"].str.lower().str.contains(q, na=False)
            | dd_view["Tipe_Semantik"].str.lower().str.contains(q, na=False)
        )
        dd_view = dd_view[mask]

    st.dataframe(
        dd_view[
            [
                "No",
                "Nama_Kolom_Bersih",
                "Blok_Fitur",
                "Tipe_Semantik",
                "Jumlah_Unik",
                "Nilai_Min",
                "Nilai_Maks",
                "Deskripsi",
            ]
        ],
        hide_index=True,
        alt="Kamus data 37 kolom UCI ID 697 mencakup blok fitur, tipe semantik, rentang nilai, dan deskripsi",
    )

    with st.expander("Audit Teknis Berkas Mentah & Anomali Nama Kolom (Tahap 3)"):
        st.markdown(
            f"- **Berkas Mentah Read-Only:** `data/raw/data.csv` ({s03['raw_files']['csv_bytes']:,} byte) | "
            f"SHA-256: `{s03['raw_files']['csv_sha256'][:16]}...`\n"
            "- **Format:** Delimiter titik koma (`;`) dengan UTF-8 BOM (`utf-8-sig`).\n"
            "- **Anomali Nama Kolom Terdeteksi:** Kolom `'Daytime/evening attendance\\t'` mengandung karakter tab "
            "di akhir (dibersihkan deterministik via `.strip()`) dan ejaan asli `'Nacionality'` dipertahankan konsisten.\n"
            "- **Pemetaan Semantik:** 9 fitur berkode integer sebenarnya adalah **kategorikal nominal** "
            "(seperti `Course`, `Application mode`, `Nacionality`) sehingga wajib diolah melalui `OneHotEncoder(min_frequency=20)` "
            "bukan diperlakukan sebagai angka ordinal."
        )

with tab_split:
    st.subheader("Verifikasi Stratifikasi Partisi 70% Train / 15% Validation / 15% Test")
    split_summary = (
        df_all.groupby(["Partisi", "Target_3Kelas"])
        .size()
        .reset_index(name="Jumlah")
    )
    totals = df_all.groupby("Partisi").size().rename("Total_Partisi")
    split_summary = split_summary.merge(totals, on="Partisi")
    split_summary["Persentase"] = (split_summary["Jumlah"] / split_summary["Total_Partisi"] * 100).round(2)

    chart_split = (
        alt.Chart(split_summary)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Partisi:N", title="Partisi Data", sort=["Train (70%)", "Validation (15%)", "Test (15%)"]),
            y=alt.Y("Persentase:Q", title="Proporsi Kelas (%)"),
            color=alt.Color(
                "Target_3Kelas:N",
                title="Kelas Asli",
                scale=alt.Scale(
                    domain=["Graduate", "Enrolled", "Dropout"],
                    range=["#16A34A", "#D97706", "#DC2626"],
                ),
            ),
            xOffset="Target_3Kelas:N",
            tooltip=["Partisi", "Target_3Kelas", "Jumlah", "Persentase"],
        )
        .properties(height=340)
    )
    st.altair_chart(
        chart_split,
        alt="Perbandingan proporsi tiga kelas target Graduate, Enrolled, dan Dropout yang identik pada partisi Train, Validation, dan Test",
    )

    pivot_tbl = (
        df_all.pivot_table(
            index="Partisi",
            columns="Target_3Kelas",
            values="Target_Dropout",
            aggfunc="count",
        )
        .reindex(["Train (70%)", "Validation (15%)", "Test (15%)"])
        .reset_index()
    )
    pivot_tbl["Total"] = pivot_tbl[["Dropout", "Enrolled", "Graduate"]].sum(axis=1)
    pivot_tbl["Dropout (%)"] = (pivot_tbl["Dropout"] / pivot_tbl["Total"] * 100).round(2)
    st.table(
        pivot_tbl,
        alt="Tabel ringkasan jumlah sampel dan persentase Dropout pada masing-masing partisi stratifikasi",
    )

    fig03 = get_figure_path("fig03_target_distribution.png")
    if fig03.exists():
        with st.expander("Lihat Figur Ilmiah Tahap 3 (Distribusi 3-Kelas & Formulasi Biner)"):
            st.image(
                str(fig03),
                caption="Distribusi 3-kelas asli vs formulasi target biner (Tahap 3).",
                alt="Grafik distribusi tiga kelas asli Graduate, Dropout, Enrolled dibandingkan formulasi biner Dropout dan Non-Dropout",
            )
