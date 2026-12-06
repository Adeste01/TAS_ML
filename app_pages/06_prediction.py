"""Halaman 6 — Prediction: Prediksi Risiko Individu, Penjelasan SHAP Lokal, Persona & Simulasi What-If."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app_utils import get_predictor, load_dataset_bundle
from inference import (
    COMMON_COURSE_CODES,
    DEFAULT_EARLY_WARNING_THRESHOLD,
    DEFAULT_STANDARD_THRESHOLD,
    MARITAL_STATUS_OPTIONS,
    get_default_student_record,
    get_preset_profiles,
    validate_student_input,
)

st.caption(
    "Formulir prediksi risiko putus studi individu berbasis model tersimpan, dilengkapi validasi integritas masukan, "
    "segmentasi persona K-Means (C1–C4), penjelasan lokal TreeSHAP, dan simulator intervensi 'What-If' non-kausal."
)

predictor = get_predictor()
df_all, splits = load_dataset_bundle()
presets = get_preset_profiles()

# Inisialisasi session state halaman prediksi
if "pred_record" not in st.session_state:
    st.session_state.pred_record = get_default_student_record()
if "pred_form_version" not in st.session_state:
    st.session_state.pred_form_version = 0
if "pred_source_note" not in st.session_state:
    st.session_state.pred_source_note = "Profil Baku (Median/Modus Train Set)"
if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None
if "last_valid_record" not in st.session_state:
    st.session_state.last_valid_record = None
if "last_model_key" not in st.session_state:
    st.session_state.last_model_key = "gb"
if "last_threshold" not in st.session_state:
    st.session_state.last_threshold = DEFAULT_EARLY_WARNING_THRESHOLD
if "pred_run_id" not in st.session_state:
    st.session_state.pred_run_id = 0

# Bagian 1: Pemilih Profil Cepat (Preset Unseen & Sampel Test Set)
with st.container(border=True):
    st.subheader(":material/groups: Muat Profil Cepat (Contoh Uji atau Sampel Test Set)")
    preset_names = list(presets.keys())
    p_cols = st.columns(4)
    for col, pname in zip(p_cols, preset_names):
        short_lbl = pname.split(" — ")[0] + ": " + pname.split(" — ")[1].split(" (")[0]
        if col.button(short_lbl, width="stretch", key=f"btn_preset_{short_lbl}"):
            st.session_state.pred_record = dict(presets[pname])
            st.session_state.pred_form_version += 1
            st.session_state.pred_source_note = pname
            st.session_state.last_prediction = None
            st.rerun()

    tcol1, tcol2, tcol3 = st.columns([2, 2, 1])
    df_test_only = df_all.iloc[splits["test"]].reset_index(drop=True)
    with tcol1:
        test_idx_pick = st.number_input(
            "Atau pilih indeks mahasiswa dari Test Set (0–663)",
            min_value=0,
            max_value=len(df_test_only) - 1,
            value=0,
            step=1,
            key="test_row_picker",
        )
    with tcol2:
        reveal_truth = st.checkbox("Tampilkan status aktual Test Set saat dimuat", value=False)
    with tcol3:
        st.space("small")
        if st.button("Muat Test Set", width="stretch", icon=":material/download:"):
            row_series = df_test_only.iloc[int(test_idx_pick)]
            loaded = {c: row_series[c] for c in predictor.input_columns}
            st.session_state.pred_record = loaded
            st.session_state.pred_form_version += 1
            truth_txt = (
                f" (Aktual: {row_series['Target_3Kelas']})" if reveal_truth else " (Label Aktual Disembunyikan)"
            )
            st.session_state.pred_source_note = f"Sampel Test Set Indeks #{int(test_idx_pick)}{truth_txt}"
            st.session_state.last_prediction = None
            st.rerun()

    st.caption(f"Profil aktif saat ini: **{st.session_state.pred_source_note}**")

# Bagian 2: Konfigurasi Model & Ambang Keputusan
cfg1, cfg2, cfg3 = st.columns([2, 2, 1.5])
with cfg1:
    model_choice = st.selectbox(
        "Model Inferensi",
        options=["gb", "lr"],
        format_func=lambda k: (
            "Gradient Boosting (Tuned — Model Utama)"
            if k == "gb"
            else "Logistic Regression ElasticNet (Tuned — Pembanding)"
        ),
        key="pred_model_selector",
    )
with cfg2:
    th_mode = st.segmented_control(
        "Strategi Ambang Keputusan",
        options=["Peringatan Dini (0,24)", "Baku (0,50)", "Kustom"],
        default="Peringatan Dini (0,24)",
        selection_mode="single",
        key="pred_th_mode",
    )
with cfg3:
    if th_mode == "Baku (0,50)":
        active_threshold = DEFAULT_STANDARD_THRESHOLD
        st.metric("Ambang Aktif (t)", "0,50")
    elif th_mode == "Kustom":
        active_threshold = st.slider(
            "Nilai Ambang (t)",
            min_value=0.10,
            max_value=0.80,
            value=DEFAULT_EARLY_WARNING_THRESHOLD,
            step=0.01,
            key="pred_custom_th",
        )
    else:
        active_threshold = DEFAULT_EARLY_WARNING_THRESHOLD
        st.metric("Ambang Aktif (t)", "0,24")

# Bagian 3: Formulir Input Tervalidasi (36 Fitur — Fitur Inti di Depan, Lanjutan di Expander)
rec = st.session_state.pred_record
v = st.session_state.pred_form_version

with st.form(key="student_prediction_form"):
    st.subheader(":material/tune: Data Profil Akademik & Finansial Mahasiswa")
    f1, f2, f3 = st.columns(3)

    with f1:
        st.markdown("**1. Demografi & Finansial**")
        age = st.number_input(
            "Usia saat Masuk (tahun)",
            min_value=16,
            max_value=80,
            value=int(rec["Age at enrollment"]),
            step=1,
            key=f"age_{v}",
        )
        gender = st.selectbox(
            "Jenis Kelamin",
            options=[0, 1],
            index=int(rec["Gender"]),
            format_func=lambda x: "Perempuan (0)" if x == 0 else "Laki-laki (1)",
            key=f"gender_{v}",
        )
        tuition_ok = st.selectbox(
            "Pembayaran SPP Tepat Waktu",
            options=[1, 0],
            index=0 if int(rec["Tuition fees up to date"]) == 1 else 1,
            format_func=lambda x: "Ya — Lancar (1)" if x == 1 else "Tidak — Menunggak (0)",
            key=f"tuition_{v}",
        )
        debtor = st.selectbox(
            "Status Penunggak (Debtor)",
            options=[0, 1],
            index=int(rec["Debtor"]),
            format_func=lambda x: "Tidak (0)" if x == 0 else "Ya — Menunggak (1)",
            key=f"debtor_{v}",
        )
        scholarship = st.selectbox(
            "Penerima Beasiswa",
            options=[0, 1],
            index=int(rec["Scholarship holder"]),
            format_func=lambda x: "Bukan Penerima (0)" if x == 0 else "Penerima Beasiswa (1)",
            key=f"scholar_{v}",
        )
        admission_grade = st.number_input(
            "Nilai Seleksi Masuk (0–200)",
            min_value=0.0,
            max_value=200.0,
            value=float(rec["Admission grade"]),
            step=0.5,
            key=f"adm_grade_{v}",
        )

    with f2:
        st.markdown("**2. Performa Akademik Semester 1**")
        enr1 = st.number_input(
            "MK Diambil Sem. 1 (enrolled)",
            min_value=0,
            max_value=30,
            value=int(rec["Curricular units 1st sem (enrolled)"]),
            step=1,
            key=f"enr1_{v}",
        )
        ev1 = st.number_input(
            "Evaluasi Diikuti Sem. 1 (evaluations)",
            min_value=0,
            max_value=45,
            value=int(rec["Curricular units 1st sem (evaluations)"]),
            step=1,
            key=f"ev1_{v}",
        )
        app1 = st.number_input(
            "MK Lulus Sem. 1 (approved)",
            min_value=0,
            max_value=30,
            value=int(rec["Curricular units 1st sem (approved)"]),
            step=1,
            key=f"app1_{v}",
        )
        grd1 = st.number_input(
            "Rata-rata Nilai Sem. 1 (0–20)",
            min_value=0.0,
            max_value=20.0,
            value=float(rec["Curricular units 1st sem (grade)"]),
            step=0.1,
            key=f"grd1_{v}",
        )
        cred1 = st.number_input(
            "MK Diakui/Konversi Sem. 1 (credited)",
            min_value=0,
            max_value=25,
            value=int(rec["Curricular units 1st sem (credited)"]),
            step=1,
            key=f"cred1_{v}",
        )
        wev1 = st.number_input(
            "MK Tanpa Ujian Sem. 1",
            min_value=0,
            max_value=25,
            value=int(rec["Curricular units 1st sem (without evaluations)"]),
            step=1,
            key=f"wev1_{v}",
        )

    with f3:
        st.markdown("**3. Performa Akademik Semester 2**")
        enr2 = st.number_input(
            "MK Diambil Sem. 2 (enrolled)",
            min_value=0,
            max_value=30,
            value=int(rec["Curricular units 2nd sem (enrolled)"]),
            step=1,
            key=f"enr2_{v}",
        )
        ev2 = st.number_input(
            "Evaluasi Diikuti Sem. 2 (evaluations)",
            min_value=0,
            max_value=45,
            value=int(rec["Curricular units 2nd sem (evaluations)"]),
            step=1,
            key=f"ev2_{v}",
        )
        app2 = st.number_input(
            "MK Lulus Sem. 2 (approved)",
            min_value=0,
            max_value=30,
            value=int(rec["Curricular units 2nd sem (approved)"]),
            step=1,
            key=f"app2_{v}",
        )
        grd2 = st.number_input(
            "Rata-rata Nilai Sem. 2 (0–20)",
            min_value=0.0,
            max_value=20.0,
            value=float(rec["Curricular units 2nd sem (grade)"]),
            step=0.1,
            key=f"grd2_{v}",
        )
        cred2 = st.number_input(
            "MK Diakui/Konversi Sem. 2 (credited)",
            min_value=0,
            max_value=25,
            value=int(rec["Curricular units 2nd sem (credited)"]),
            step=1,
            key=f"cred2_{v}",
        )
        wev2 = st.number_input(
            "MK Tanpa Ujian Sem. 2",
            min_value=0,
            max_value=25,
            value=int(rec["Curricular units 2nd sem (without evaluations)"]),
            step=1,
            key=f"wev2_{v}",
        )

    with st.expander("Pengaturan Lanjutan (Program Studi, Kualifikasi, Orang Tua & Makroekonomi)"):
        a1, a2, a3 = st.columns(3)
        with a1:
            course_opts = list(COMMON_COURSE_CODES)
            curr_course = int(rec["Course"])
            if curr_course not in course_opts:
                course_opts.append(curr_course)
            course = st.selectbox(
                "Kode Program Studi (Course)",
                options=course_opts,
                index=course_opts.index(curr_course),
                format_func=lambda c: f"Kode Prodi {c}",
                key=f"course_{v}",
            )
            daytime = st.selectbox(
                "Jadwal Perkuliahan",
                options=[1, 0],
                index=0 if int(rec["Daytime/evening attendance"]) == 1 else 1,
                format_func=lambda x: "Kelas Pagi/Siang (1)" if x == 1 else "Kelas Malam (0)",
                key=f"daytime_{v}",
            )
            marital_opts = list(MARITAL_STATUS_OPTIONS.keys())
            curr_marital = int(rec["Marital status"])
            marital = st.selectbox(
                "Status Pernikahan",
                options=marital_opts,
                index=marital_opts.index(curr_marital) if curr_marital in marital_opts else 0,
                format_func=lambda x: MARITAL_STATUS_OPTIONS[x],
                key=f"marital_{v}",
            )
            displaced = st.selectbox(
                "Mahasiswa Perantau (Displaced)",
                options=[1, 0],
                index=0 if int(rec["Displaced"]) == 1 else 1,
                format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)",
                key=f"displaced_{v}",
            )
            special_needs = st.selectbox(
                "Kebutuhan Pendidikan Khusus",
                options=[0, 1],
                index=int(rec["Educational special needs"]),
                format_func=lambda x: "Tidak (0)" if x == 0 else "Ya (1)",
                key=f"special_{v}",
            )
            international = st.selectbox(
                "Mahasiswa Internasional",
                options=[0, 1],
                index=int(rec["International"]),
                format_func=lambda x: "Domestik (0)" if x == 0 else "Internasional (1)",
                key=f"intl_{v}",
            )
        with a2:
            app_mode = st.number_input("Kode Jalur Pendaftaran (Application mode)", min_value=1, max_value=60, value=int(rec["Application mode"]), step=1, key=f"appmode_{v}")
            app_order = st.number_input("Urutan Pilihan Prodi (0–9)", min_value=0, max_value=9, value=int(rec["Application order"]), step=1, key=f"apporder_{v}")
            prev_qual = st.number_input("Kode Kualifikasi Sebelumnya", min_value=1, max_value=50, value=int(rec["Previous qualification"]), step=1, key=f"prevqual_{v}")
            prev_grade = st.number_input("Nilai Kualifikasi Sebelumnya (0–200)", min_value=0.0, max_value=200.0, value=float(rec["Previous qualification (grade)"]), step=0.5, key=f"prevgrade_{v}")
            nationality = st.number_input("Kode Kewarganegaraan (Nacionality)", min_value=1, max_value=120, value=int(rec["Nacionality"]), step=1, key=f"nat_{v}")
        with a3:
            m_qual = st.number_input("Kode Pendidikan Ibu", min_value=1, max_value=50, value=int(rec["Mother's qualification"]), step=1, key=f"mqual_{v}")
            f_qual = st.number_input("Kode Pendidikan Ayah", min_value=1, max_value=50, value=int(rec["Father's qualification"]), step=1, key=f"fqual_{v}")
            m_occ = st.number_input("Kode Pekerjaan Ibu", min_value=0, max_value=200, value=int(rec["Mother's occupation"]), step=1, key=f"mocc_{v}")
            f_occ = st.number_input("Kode Pekerjaan Ayah", min_value=0, max_value=200, value=int(rec["Father's occupation"]), step=1, key=f"focc_{v}")
            unemp = st.number_input("Tingkat Pengangguran (%)", min_value=0.0, max_value=40.0, value=float(rec["Unemployment rate"]), step=0.1, key=f"unemp_{v}")
            infl = st.number_input("Laju Inflasi (%)", min_value=-5.0, max_value=25.0, value=float(rec["Inflation rate"]), step=0.1, key=f"infl_{v}")
            gdp = st.number_input("Pertumbuhan GDP", min_value=-15.0, max_value=15.0, value=float(rec["GDP"]), step=0.1, key=f"gdp_{v}")

    submitted = st.form_submit_button(
        "Jalankan Prediksi Risiko & Analisis SHAP Lokal",
        type="primary",
        icon=":material/play_arrow:",
        width="stretch",
    )

if submitted:
    candidate_record = {
        "Marital status": int(marital),
        "Application mode": int(app_mode),
        "Application order": int(app_order),
        "Course": int(course),
        "Daytime/evening attendance": int(daytime),
        "Previous qualification": int(prev_qual),
        "Previous qualification (grade)": float(prev_grade),
        "Nacionality": int(nationality),
        "Mother's qualification": int(m_qual),
        "Father's qualification": int(f_qual),
        "Mother's occupation": int(m_occ),
        "Father's occupation": int(f_occ),
        "Admission grade": float(admission_grade),
        "Displaced": int(displaced),
        "Educational special needs": int(special_needs),
        "Debtor": int(debtor),
        "Tuition fees up to date": int(tuition_ok),
        "Gender": int(gender),
        "Scholarship holder": int(scholarship),
        "Age at enrollment": int(age),
        "International": int(international),
        "Curricular units 1st sem (credited)": int(cred1),
        "Curricular units 1st sem (enrolled)": int(enr1),
        "Curricular units 1st sem (evaluations)": int(ev1),
        "Curricular units 1st sem (approved)": int(app1),
        "Curricular units 1st sem (grade)": float(grd1),
        "Curricular units 1st sem (without evaluations)": int(wev1),
        "Curricular units 2nd sem (credited)": int(cred2),
        "Curricular units 2nd sem (enrolled)": int(enr2),
        "Curricular units 2nd sem (evaluations)": int(ev2),
        "Curricular units 2nd sem (approved)": int(app2),
        "Curricular units 2nd sem (grade)": float(grd2),
        "Curricular units 2nd sem (without evaluations)": int(wev2),
        "Unemployment rate": float(unemp),
        "Inflation rate": float(infl),
        "GDP": float(gdp),
    }

    is_valid, val_errors = validate_student_input(candidate_record, required_columns=predictor.input_columns)
    if not is_valid:
        st.session_state.last_prediction = None
        st.error(
            "**Validasi Masukan Gagal — Perbaiki Inkonsistensi Data Sebelum Prediksi:**\n"
            + "\n".join(f"- {err}" for err in val_errors),
            icon=":material/error:",
        )
    else:
        st.session_state.pred_record = candidate_record
        st.session_state.last_valid_record = candidate_record
        st.session_state.last_model_key = model_choice
        st.session_state.last_threshold = active_threshold
        st.session_state.pred_run_id += 1
        st.session_state.last_prediction = predictor.predict_single(
            candidate_record,
            threshold=active_threshold,
            model_key=model_choice,
            top_k_shap=8,
        )

# Bagian 4: Tampilan Hasil Prediksi, Persona K-Means, SHAP Lokal & Simulator What-If
res = st.session_state.last_prediction
if res is not None:
    st.divider()
    st.subheader(":material/analytics: Hasil Prediksi & Diagnostik Risiko Individu")

    zone = res["risk_zone"]
    persona = res["persona"]
    expl = res["explanation"]
    eng = persona["engineered_summary"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Probabilitas Putus Studi", f"{res['probability_pct']:.2f}%", f"Ambang t = {res['threshold_used']:.2f}", border=True)
    k2.metric("Zona Risiko Operasional", zone["zone_code"], zone["zone_label"].split(" — ")[-1], delta_color="off", border=True)
    k3.metric("Klaster Persona K-Means", persona["cluster_code"], f"Pass Rate S2: {eng['pass_rate_sem2'] * 100:.1f}%", delta_color="off", border=True)
    k4.metric("Latensi Inferensi", f"{res['latency_ms']:.1f} ms", res["model_key"].upper(), delta_color="off", border=True)

    # Status Banner & Rekomendasi
    rcol1, rcol2 = st.columns(2)
    with rcol1:
        with st.container(border=True):
            st.markdown(f"**Keputusan Klasifikasi ({res['model_label']})**")
            getattr(st, zone["severity"])(f"**{zone['zone_label']}** — {res['predicted_label']}")
            st.markdown(f"**Rekomendasi Zona:** {zone['action_summary']}")
    with rcol2:
        with st.container(border=True):
            st.markdown(f"**Segmentasi Persona Akademik: `{persona['persona_name']}`**")
            st.markdown(f"**Rekomendasi Persona:** {persona['recommendation']}")
            st.caption(
                f"Fitur Rekayasa Terhitung: Skor Risiko Finansial = `{eng['financial_risk_score']:.0f}/3`, "
                f"Rasio Lulus S1 = `{eng['pass_rate_sem1'] * 100:.1f}%`, "
                f"Rasio Lulus S2 = `{eng['pass_rate_sem2'] * 100:.1f}%`, "
                f"MK Gagal S2 = `{eng['failed_units_sem2']:.0f}`."
            )

    # Penjelasan Lokal SHAP
    st.subheader(":material/insights: Penjelasan Lokal Faktor Pendorong Risiko (Explainable AI)")
    st.caption(
        f"Metode: **{expl['method']}** | Nilai Dasar `E[f(x)] = {expl['base_value_log_odds']:.4f}` → "
        f"Log-Odds Prediksi = `{expl['predicted_log_odds']:.4f}`"
    )
    shap_df = pd.DataFrame(expl["top_contributions"])
    chart_local_shap = (
        alt.Chart(shap_df)
        .mark_bar(cornerRadius=4)
        .encode(
            y=alt.Y("label_id:N", sort=shap_df["label_id"].tolist(), title="Top 8 Faktor Paling Berpengaruh"),
            x=alt.X("kontribusi_log_odds:Q", title="Kontribusi terhadap Log-Odds Putus Studi"),
            color=alt.Color(
                "arah:N",
                title="Arah Pengaruh",
                scale=alt.Scale(
                    domain=["Menaikkan Risiko (+)", "Menurunkan Risiko (-)"],
                    range=["#DC2626", "#16A34A"],
                ),
            ),
            tooltip=["label_id", "fitur_asli", "kontribusi_log_odds", "arah"],
        )
        .properties(height=300)
    )
    zero_rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#334155", strokeWidth=1.5).encode(x="x:Q")
    st.altair_chart(
        chart_local_shap + zero_rule,
        alt="Grafik batang horizontal kontribusi lokal delapan fitur paling berpengaruh dalam skala log-odds",
    )

    with st.expander("Lihat Tabel Kontribusi Fitur Lokal Lengkap"):
        st.table(
            shap_df[["label_id", "kontribusi_log_odds", "arah"]],
            alt="Tabel rincian nilai kontribusi log-odds delapan fitur utama untuk profil mahasiswa ini",
        )

    # Bagian 5: Simulator Intervensi "What-If" (Non-Kausal)
    st.divider()
    st.subheader(":material/science: Simulator Skenario 'What-If' (Eksplorasi Intervensi Non-Kausal)")
    base_rec = st.session_state.last_valid_record
    rid = st.session_state.pred_run_id

    w1, w2, w3, w4, w5 = st.columns(5)
    with w1:
        wi_spp = st.selectbox(
            "Simulasi SPP Lancar",
            options=[1, 0],
            index=0 if int(base_rec["Tuition fees up to date"]) == 1 else 1,
            format_func=lambda x: "Lancar (1)" if x == 1 else "Menunggak (0)",
            key=f"wi_spp_{rid}",
        )
    with w2:
        wi_debt = st.selectbox(
            "Simulasi Status Debtor",
            options=[0, 1],
            index=int(base_rec["Debtor"]),
            format_func=lambda x: "Tidak (0)" if x == 0 else "Penunggak (1)",
            key=f"wi_debt_{rid}",
        )
    with w3:
        wi_sch = st.selectbox(
            "Simulasi Beasiswa",
            options=[0, 1],
            index=int(base_rec["Scholarship holder"]),
            format_func=lambda x: "Non-Beasiswa (0)" if x == 0 else "Beasiswa (1)",
            key=f"wi_sch_{rid}",
        )
    with w4:
        max_enr2 = max(int(base_rec["Curricular units 2nd sem (enrolled)"]), 6)
        wi_app2 = st.slider(
            "Simulasi MK Lulus Sem. 2",
            min_value=0,
            max_value=max_enr2,
            value=min(int(base_rec["Curricular units 2nd sem (approved)"]), max_enr2),
            key=f"wi_app2_{rid}",
        )
    with w5:
        default_wi_grd = float(base_rec["Curricular units 2nd sem (grade)"]) if wi_app2 > 0 else 0.0
        if wi_app2 > 0 and default_wi_grd == 0.0:
            default_wi_grd = 12.0
        wi_grd2 = st.slider(
            "Simulasi Nilai Sem. 2",
            min_value=0.0,
            max_value=20.0,
            value=float(default_wi_grd),
            step=0.5,
            key=f"wi_grd2_{rid}",
        )

    wi_res = predictor.simulate_what_if(
        base_rec,
        overrides={
            "Tuition fees up to date": int(wi_spp),
            "Debtor": int(wi_debt),
            "Scholarship holder": int(wi_sch),
            "Curricular units 2nd sem (approved)": int(wi_app2),
            "Curricular units 2nd sem (grade)": float(wi_grd2 if wi_app2 > 0 else 0.0),
        },
        threshold=st.session_state.last_threshold,
        model_key=st.session_state.last_model_key,
    )

    wc1, wc2, wc3 = st.columns(3)
    wc1.metric("Probabilitas Awal", f"{wi_res['before']['probability_pct']:.2f}%", wi_res["before"]["risk_zone"]["zone_code"], delta_color="off", border=True)
    wc2.metric(
        "Probabilitas Simulasi",
        f"{wi_res['after']['probability_pct']:.2f}%",
        f"{wi_res['delta_pct_points']:+.2f} poin %",
        delta_color="inverse",
        border=True,
    )
    wc3.metric("Pergeseran Persona", wi_res["after"]["persona"]["cluster_code"], f"Zona: {wi_res['after']['risk_zone']['zone_code']}", delta_color="off", border=True)

    wi_df = pd.DataFrame(
        [
            {"Skenario": "1. Kondisi Awal", "Probabilitas (%)": wi_res["before"]["probability_pct"]},
            {"Skenario": "2. Simulasi What-If", "Probabilitas (%)": wi_res["after"]["probability_pct"]},
        ]
    )
    chart_wi = (
        alt.Chart(wi_df)
        .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, size=36)
        .encode(
            y=alt.Y("Skenario:N", title=None),
            x=alt.X("Probabilitas (%):Q", scale=alt.Scale(domain=[0, 100]), title="Probabilitas Risiko Putus Studi (%)"),
            color=alt.Color("Skenario:N", scale=alt.Scale(range=["#64748B", "#1D4ED8"]), legend=None),
            tooltip=["Skenario", "Probabilitas (%)"],
        )
        .properties(height=150)
    )
    st.altair_chart(
        chart_wi,
        alt="Perbandingan probabilitas risiko putus studi sebelum dan sesudah simulasi skenario What-If",
    )
    st.info(wi_res["disclaimer"], icon=":material/info:")
