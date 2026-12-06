"""
Aplikasi Web & Dashboard Interaktif Pembelajaran Mesin Terjelaskan (Explainable ML)
Sistem Peringatan Dini Risiko Putus Studi dan Segmentasi Profil Akademik Mahasiswa

Proyek TAS BD003 – Machine Learning / RPS MR-446
Program Magister Sains Data, Fakultas Sains dan Matematika, UKSW (Semester Ganjil 2026/2027)
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="DropoutML UKSW — Sistem Peringatan Dini Risiko Putus Studi",
    page_icon=":material/school:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

pages = [
    st.Page("app_pages/01_home.py", title="Home", icon=":material/home:", default=True),
    st.Page("app_pages/02_dataset.py", title="Dataset", icon=":material/database:"),
    st.Page("app_pages/03_exploration.py", title="Exploration", icon=":material/query_stats:"),
    st.Page("app_pages/04_modelling.py", title="Modelling", icon=":material/model_training:"),
    st.Page("app_pages/05_evaluation.py", title="Evaluation", icon=":material/fact_check:"),
    st.Page("app_pages/06_prediction.py", title="Prediction", icon=":material/online_prediction:"),
    st.Page("app_pages/07_conclusion.py", title="Conclusion", icon=":material/summarize:"),
]

page = st.navigation(pages, position="top")

with st.sidebar:
    st.markdown("### DropoutML UKSW")
    st.caption(
        "TAS BD003 – Machine Learning / RPS MR-446\n\n"
        "Magister Sains Data, FSM UKSW\n\n"
        "Semester Ganjil 2026/2027"
    )
    st.divider()
    st.markdown("**Model Produksi Aktif**")
    st.caption(
        "- Model Utama: `Gradient Boosting (Tuned)`\n"
        "- Model Pembanding: `Logistic Regression ElasticNet`\n"
        "- Segmentasi: `K-Means Persona (K = 4)`\n"
        "- Ambang Peringatan Dini: `t = 0,24`\n"
        "- Test ROC-AUC: `0,9371` | Test F1: `0,8309`"
    )
    st.divider()
    st.caption(
        "Dataset: UCI ML Repository ID 697 (Realinho et al., 2022, lisensi CC BY 4.0). "
        "Aplikasi ini berfungsi sebagai sistem pendukung keputusan non-kausal."
    )

st.title(page.title, icon=page.icon)
page.run()
