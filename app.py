from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Predictive Maintenance — Mesin Milling (AI4I 2020)",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# CUSTOM CSS: LOCK WARNA UI, JARAK HEADER BANNER, & ROUNDED PILL TABS
# ==============================================================================
st.markdown(
    """
    <style>
    /* Paksa browser & komponen native mengikuti skema warna terang yang konsisten */
    :root, html, body, .stApp {
        color-scheme: light !important;
    }

    /* Background utama dengan gradasi lembut + pola grid teknik halus */
    .stApp {
        background-color: #eef2f7 !important;
        background-image:
            radial-gradient(at 0% 0%, rgba(37, 99, 235, 0.11) 0px, transparent 50%),
            radial-gradient(at 100% 0%, rgba(14, 165, 233, 0.11) 0px, transparent 50%),
            linear-gradient(rgba(15, 23, 42, 0.035) 1px, transparent 1px),
            linear-gradient(90deg, rgba(15, 23, 42, 0.035) 1px, transparent 1px) !important;
        background-size: 100% 100%, 100% 100%, 28px 28px, 28px 28px !important;
        color: #0f172a !important;
    }

    /* Header bar atas transparan agar tidak memotong bagian atas Hero Banner */
    header[data-testid="stHeader"] {
        background-color: transparent !important;
    }
    header[data-testid="stHeader"] * {
        color: #0f172a !important;
    }

    /* Beri jarak atas yang cukup agar Hero Banner tidak tertindih toolbar Streamlit */
    .block-container {
        padding-top: 3.75rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1200px;
    }

    /* =========================================================================
       LOCK WARNA TEKS DI AREA UTAMA (MAIN CONTENT)
       ========================================================================= */
    section.main h1,
    section.main h2,
    section.main h3,
    section.main h4,
    [data-testid="stMain"] h1,
    [data-testid="stMain"] h2,
    [data-testid="stMain"] h3,
    [data-testid="stMain"] h4 {
        color: #0f172a !important;
    }

    [data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] li,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] span {
        color: #1e293b !important;
    }

    [data-testid="stMain"] [data-testid="stCaptionContainer"],
    [data-testid="stMain"] [data-testid="stCaptionContainer"] p {
        color: #475569 !important;
    }

    [data-testid="stMain"] label,
    [data-testid="stMain"] [data-testid="stWidgetLabel"] p {
        color: #334155 !important;
        font-weight: 600 !important;
    }

    /* =========================================================================
       HERO BANNER HEADER (LOCK SEMUA TEKS PUTIH & PILL BADGE)
       ========================================================================= */
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #0284c7 100%) !important;
        padding: 1.75rem 2rem;
        border-radius: 16px;
        color: #ffffff !important;
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.22);
        margin-bottom: 1.35rem;
        border: 1px solid rgba(255, 255, 255, 0.14);
    }
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] .hero-banner,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] .hero-banner div,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] .hero-banner span,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] .hero-banner p,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] .hero-banner b {
        color: #ffffff !important;
    }
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] .hero-banner .hero-badge {
        display: inline-block;
        background: rgba(56, 189, 248, 0.22);
        border: 1px solid rgba(56, 189, 248, 0.5);
        color: #bae6fd !important;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        margin-bottom: 0.65rem;
        text-transform: uppercase;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        margin: 0 0 0.45rem 0;
        line-height: 1.25;
        color: #ffffff !important;
    }
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] .hero-banner .hero-subtitle {
        font-size: 0.95rem;
        color: #e2e8f0 !important;
        margin: 0 0 1rem 0;
        line-height: 1.5;
    }
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] .hero-banner .hero-subtitle a {
        color: #7dd3fc !important;
        text-decoration: underline;
        font-weight: 600;
    }
    .hero-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
    }
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] .hero-banner .hero-pill {
        background: rgba(15, 23, 42, 0.52);
        border: 1px solid rgba(255, 255, 255, 0.2);
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        font-size: 0.82rem;
        color: #f1f5f9 !important;
    }

    /* =========================================================================
       STYLING & LOCK WARNA TABS (BENTUK ROUNDED PILL / KAPSUL HALUS)
       ========================================================================= */
    [data-testid="stMain"] .stTabs [data-baseweb="tab-list"] {
        gap: 10px !important;
        background-color: rgba(255, 255, 255, 0.92) !important;
        padding: 0.45rem 0.55rem !important;
        border-radius: 16px !important;
        border: 1px solid rgba(203, 213, 225, 0.9) !important;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04) !important;
    }
    /* Sembunyikan garis bawah & border kotak bawaan BaseWeb tab */
    [data-testid="stMain"] .stTabs [data-baseweb="tab-highlight"],
    [data-testid="stMain"] .stTabs [data-baseweb="tab-border"] {
        display: none !important;
    }
    [data-testid="stMain"] .stTabs button[data-baseweb="tab"],
    [data-testid="stMain"] .stTabs [data-baseweb="tab"] {
        border-radius: 999px !important;
        padding: 0.5rem 1.25rem !important;
        font-weight: 600 !important;
        color: #334155 !important;
        background-color: transparent !important;
        border: 1px solid transparent !important;
        transition: all 0.2s ease !important;
    }
    [data-testid="stMain"] .stTabs button[data-baseweb="tab"]:hover,
    [data-testid="stMain"] .stTabs [data-baseweb="tab"]:hover {
        background-color: #e2e8f0 !important;
        color: #0f172a !important;
    }
    [data-testid="stMain"] .stTabs button[data-baseweb="tab"] p,
    [data-testid="stMain"] .stTabs button[data-baseweb="tab"] span,
    [data-testid="stMain"] .stTabs [data-baseweb="tab"] p,
    [data-testid="stMain"] .stTabs [data-baseweb="tab"] span {
        color: #334155 !important;
        margin: 0 !important;
    }
    [data-testid="stMain"] .stTabs button[data-baseweb="tab"][aria-selected="true"],
    [data-testid="stMain"] .stTabs [data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 100%) !important;
        color: #ffffff !important;
        box-shadow: 0 4px 10px rgba(30, 58, 138, 0.24) !important;
    }
    [data-testid="stMain"] .stTabs button[data-baseweb="tab"][aria-selected="true"] p,
    [data-testid="stMain"] .stTabs button[data-baseweb="tab"][aria-selected="true"] span,
    [data-testid="stMain"] .stTabs [data-baseweb="tab"][aria-selected="true"] p,
    [data-testid="stMain"] .stTabs [data-baseweb="tab"][aria-selected="true"] span {
        color: #ffffff !important;
    }

    /* =========================================================================
       LOCK WARNA INPUT NUMBER, TOMBOL STEP (+/-), & FILE UPLOADER
       ========================================================================= */
    [data-testid="stMain"] [data-baseweb="input"],
    [data-testid="stMain"] [data-baseweb="base-input"] {
        background-color: #f8fafc !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 10px !important;
    }

    [data-testid="stMain"] input {
        color: #0f172a !important;
        -webkit-text-fill-color: #0f172a !important;
        background-color: transparent !important;
    }

    [data-testid="stMain"] [data-testid="stNumberInputStepDown"],
    [data-testid="stMain"] [data-testid="stNumberInputStepUp"] {
        background-color: #e2e8f0 !important;
        color: #0f172a !important;
        border-left: 1px solid #cbd5e1 !important;
    }
    [data-testid="stMain"] [data-testid="stNumberInputStepDown"] svg,
    [data-testid="stMain"] [data-testid="stNumberInputStepUp"] svg {
        fill: #0f172a !important;
        color: #0f172a !important;
    }

    /* Dropzone Upload CSV */
    [data-testid="stMain"] [data-testid="stFileUploaderDropzone"] {
        background-color: #f8fafc !important;
        border: 1.5px dashed #94a3b8 !important;
        border-radius: 12px !important;
        color: #1e293b !important;
    }
    [data-testid="stMain"] [data-testid="stFileUploaderDropzone"] span,
    [data-testid="stMain"] [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stMain"] [data-testid="stFileUploaderDropzone"] p {
        color: #334155 !important;
    }

    /* =========================================================================
       LOCK WARNA TOMBOL (SECONDARY & PRIMARY)
       ========================================================================= */
    [data-testid="stMain"] button[kind="secondary"],
    [data-testid="stMain"] [data-testid="stBaseButton-secondary"] {
        background-color: #ffffff !important;
        color: #0f172a !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }
    [data-testid="stMain"] button[kind="secondary"]:hover,
    [data-testid="stMain"] [data-testid="stBaseButton-secondary"]:hover {
        background-color: #f1f5f9 !important;
        border-color: #94a3b8 !important;
        color: #0f172a !important;
    }
    [data-testid="stMain"] button[kind="secondary"] p,
    [data-testid="stMain"] [data-testid="stBaseButton-secondary"] p {
        color: #0f172a !important;
    }

    [data-testid="stMain"] button[kind="primary"],
    [data-testid="stMain"] [data-testid="stBaseButton-primary"],
    [data-testid="stMain"] [data-testid="stFormSubmitButton"] button {
        background-color: #1e3a8a !important;
        color: #ffffff !important;
        border: 1px solid #1e3a8a !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }
    [data-testid="stMain"] button[kind="primary"]:hover,
    [data-testid="stMain"] [data-testid="stBaseButton-primary"]:hover,
    [data-testid="stMain"] [data-testid="stFormSubmitButton"] button:hover {
        background-color: #1d4ed8 !important;
        border-color: #1d4ed8 !important;
        color: #ffffff !important;
    }
    [data-testid="stMain"] button[kind="primary"] p,
    [data-testid="stMain"] [data-testid="stBaseButton-primary"] p,
    [data-testid="stMain"] [data-testid="stFormSubmitButton"] button p {
        color: #ffffff !important;
    }

    /* =========================================================================
       LOCK WARNA METRIC & EXPANDER DI AREA UTAMA
       ========================================================================= */
    [data-testid="stMain"] [data-testid="stMetricValue"],
    [data-testid="stMain"] [data-testid="stMetricValue"] div {
        color: #0f172a !important;
    }
    [data-testid="stMain"] [data-testid="stMetricLabel"],
    [data-testid="stMain"] [data-testid="stMetricLabel"] p {
        color: #475569 !important;
    }

    [data-testid="stMain"] [data-testid="stExpander"] {
        background-color: #ffffff !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 12px !important;
    }
    [data-testid="stMain"] [data-testid="stExpander"] summary,
    [data-testid="stMain"] [data-testid="stExpander"] summary p,
    [data-testid="stMain"] [data-testid="stExpander"] summary svg {
        color: #0f172a !important;
        fill: #0f172a !important;
    }

    /* =========================================================================
       STYLING & LOCK SIDEBAR GELAP ELEGAN
       ========================================================================= */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%) !important;
        color: #f8fafc !important;
    }
    section[data-testid="stSidebar"] .stMarkdown,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] li,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #f1f5f9 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stMetricValue"],
    section[data-testid="stSidebar"] [data-testid="stMetricValue"] div {
        color: #38bdf8 !important;
        font-size: 1.35rem !important;
    }
    section[data-testid="stSidebar"] [data-testid="stMetricLabel"],
    section[data-testid="stSidebar"] [data-testid="stMetricLabel"] p {
        color: #94a3b8 !important;
    }
    section[data-testid="stSidebar"] a[data-testid="stBaseLinkButton-secondary"],
    section[data-testid="stSidebar"] button {
        background-color: rgba(255, 255, 255, 0.10) !important;
        color: #ffffff !important;
        border: 1px solid rgba(255, 255, 255, 0.25) !important;
        border-radius: 10px !important;
    }
    section[data-testid="stSidebar"] a[data-testid="stBaseLinkButton-secondary"]:hover,
    section[data-testid="stSidebar"] button:hover {
        background-color: rgba(255, 255, 255, 0.18) !important;
        color: #ffffff !important;
    }

    /* Card Container Putih Semi-Transparan */
    div[data-testid="stForm"],
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: rgba(255, 255, 255, 0.96) !important;
        border-radius: 14px;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
        border: 1px solid rgba(203, 213, 225, 0.85) !important;
    }

    /* Box Rekomendasi Teknisi */
    .action-card {
        background: #f8fafc !important;
        border-left: 4px solid #2563eb;
        padding: 0.85rem 1rem;
        border-radius: 8px;
        margin-top: 0.65rem;
        font-size: 0.9rem;
        color: #1e293b !important;
    }
    .action-card b,
    .action-card li {
        color: #1e293b !important;
    }
    .action-card-danger {
        background: #fef2f2 !important;
        border-left: 4px solid #dc2626;
        padding: 0.85rem 1rem;
        border-radius: 8px;
        margin-top: 0.65rem;
        font-size: 0.9rem;
        color: #7f1d1d !important;
    }
    .action-card-danger b,
    .action-card-danger li {
        color: #7f1d1d !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_PATH = Path(__file__).parent / "predictive_maintenance_model.joblib"
DATASET_URL = "https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset"


@st.cache_resource
def load_artifact():
    if not MODEL_PATH.exists():
        st.error(
            f"File model '{MODEL_PATH.name}' tidak ditemukan. "
            "Pastikan file tersebut berada di folder yang sama dengan app.py."
        )
        st.stop()
    return joblib.load(MODEL_PATH)


artifact = load_artifact()
model = artifact["model"]
scaler = artifact["scaler"]
features = artifact["features"]
model_name = artifact.get("model_name", "XGBoost")
metrics = artifact.get("metrics", {})

PRESETS = {
    "normal": {
        "label": "Kondisi Normal",
        "air_temp_c": 25.0,
        "process_temp_c": 35.5,
        "rpm": 1550,
        "torque": 38.0,
        "tool_wear": 45,
    },
    "overheat": {
        "label": "Risiko Panas",
        "air_temp_c": 30.5,
        "process_temp_c": 38.0,
        "rpm": 1320,
        "torque": 56.0,
        "tool_wear": 120,
    },
    "wear": {
        "label": "Keausan & Beban",
        "air_temp_c": 28.0,
        "process_temp_c": 37.5,
        "rpm": 1350,
        "torque": 64.0,
        "tool_wear": 220,
    },
}

# Inisialisasi nilai default form & riwayat simulasi
for k, v in PRESETS["normal"].items():
    if k != "label" and k not in st.session_state:
        st.session_state[k] = v

if "history" not in st.session_state:
    st.session_state["history"] = []


def apply_preset(preset_key: str) -> None:
    for k, v in PRESETS[preset_key].items():
        if k != "label":
            st.session_state[k] = v


def analyze_sensor_data(air_temp_c: float, process_temp_c: float, rpm: int, torque: float, tool_wear: int):
    air_temp_k = air_temp_c + 273.15
    process_temp_k = process_temp_c + 273.15

    input_df = pd.DataFrame(
        [
            {
                "air_temp": air_temp_k,
                "process_temp": process_temp_k,
                "rpm": rpm,
                "torque": torque,
                "tool_wear": tool_wear,
            }
        ]
    )[features]

    scaled_input = scaler.transform(input_df)
    pred = int(model.predict(scaled_input)[0])
    prob_failure = float(model.predict_proba(scaled_input)[0][1])

    power_w = torque * rpm * 2 * 3.14159265 / 60
    temp_diff = process_temp_c - air_temp_c

    hints = []
    actions = []

    if temp_diff < 8.6 and rpm < 1380:
        hints.append("Risiko Mesin Panas (selisih suhu < 8,6°C & RPM turun < 1380)")
        actions.append("Periksa sistem pendingin (coolant), sirkulasi udara, dan pelumasan spindle.")
    if tool_wear >= 200:
        hints.append("Keausan pahat mendekati/melewati batas kritis (>= 200 menit)")
        actions.append("Jadwalkan penggantian mata pahat (cutting tool) sebelum siklus pemotongan berikutnya.")
    if torque >= 55 or power_w > 9000 or power_w < 3500:
        hints.append(f"Beban torsi/daya mekanik di luar rentang ideal ({power_w:.0f} W)")
        actions.append("Sesuaikan parameter pemotongan (feed rate / kedalaman potong) untuk menstabilkan torsi.")

    if not actions:
        actions.append("Pertahankan parameter operasi saat ini dan lakukan inspeksi rutin sesuai jadwal.")

    return {
        "air_temp_c": air_temp_c,
        "process_temp_c": process_temp_c,
        "air_temp_k": air_temp_k,
        "process_temp_k": process_temp_k,
        "temp_diff": temp_diff,
        "rpm": rpm,
        "torque": torque,
        "power_w": power_w,
        "tool_wear": tool_wear,
        "pred": pred,
        "prob_failure": prob_failure,
        "hints": hints,
        "actions": actions,
    }


# ==============================================================================
# SIDEBAR: PERFORMA MODEL & PANDUAN PARAMETER OPERASIONAL
# ==============================================================================
with st.sidebar:
    st.markdown("## 🛠️ Panel Informasi Sistem")
    st.caption("Monitoring Kesehatan Mesin Milling berbasis Machine Learning.")

    st.divider()
    st.markdown(f"### 📊 Performa Model ({model_name})")
    if metrics:
        s_col1, s_col2 = st.columns(2)
        s_col1.metric("F1-Score", f"{metrics.get('F1-Score', 0):.3f}")
        s_col2.metric("ROC-AUC", f"{metrics.get('ROC-AUC', 0):.3f}")
        s_col3, s_col4 = st.columns(2)
        s_col3.metric("Recall", f"{metrics.get('Recall', 0):.3f}")
        s_col4.metric("Precision", f"{metrics.get('Precision', 0):.3f}")

    st.divider()
    st.markdown("### 📏 Batas Aman Sensor Milling")
    st.markdown(
        """
        - **Suhu Udara:** 22°C – 29°C
        - **Selisih Suhu (ΔT):** ≥ 8,6°C
        - **Kecepatan Rotasi:** 1.380 – 1.800 RPM
        - **Torsi Operasional:** 30 – 52 Nm
        - **Daya Mekanik:** 3.500 – 9.000 W
        - **Keausan Pahat:** < 200 menit
        """
    )

    st.divider()
    st.link_button(
        "📂 Buka Dataset AI4I 2020 (UCI)",
        DATASET_URL,
        use_container_width=True,
    )
    st.caption("Catatan: Input suhu pada form memakai satuan Celcius (°C) dan dikonversi otomatis ke Kelvin (K).")


# ==============================================================================
# HERO BANNER HEADER
# ==============================================================================
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-badge">Smart Manufacturing • Predictive Maintenance</div>
        <div class="hero-title">⚙️ Predictive Maintenance Mesin Milling (AI4I 2020)</div>
        <div class="hero-subtitle">
            Sistem deteksi dini potensi kegagalan proses milling berbasis <b>{model_name}</b> menggunakan dataset
            <a href="{DATASET_URL}" target="_blank">AI4I 2020 Predictive Maintenance</a>.
        </div>
        <div class="hero-pills">
            <span class="hero-pill">🤖 Model: <b>{model_name}</b></span>
            <span class="hero-pill">📡 Input: <b>5 Sensor Operasional</b></span>
            <span class="hero-pill">🌡️ Auto-Konversi: <b>°C → Kelvin</b></span>
            <span class="hero-pill">🟢 Status Engine: <b>Aktif</b></span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# NAVIGASI TAB UTAMA
# ==============================================================================
tab_realtime, tab_batch, tab_xai = st.tabs(
    [
        "🎛️ Monitoring & Prediksi Real-Time",
        "📂 Prediksi Massal (Upload CSV)",
        "📈 Analisis Fitur (XAI) & Riwayat",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: MONITORING & PREDIKSI REAL-TIME (2 KOLOM)
# ------------------------------------------------------------------------------
with tab_realtime:
    col_left, col_right = st.columns([1.05, 1.15], gap="large")

    with col_left:
        st.subheader("⚡ Simulasi Cepat (Preset)")
        btn_c1, btn_c2, btn_c3 = st.columns(3)
        btn_c1.button(
            "✅ Normal",
            use_container_width=True,
            on_click=apply_preset,
            args=("normal",),
        )
        btn_c2.button(
            "🔥 Panas",
            use_container_width=True,
            on_click=apply_preset,
            args=("overheat",),
        )
        btn_c3.button(
            "⚠️ Keausan",
            use_container_width=True,
            on_click=apply_preset,
            args=("wear",),
        )

        st.subheader("🎚️ Input Parameter Sensor")
        with st.form("sensor_form"):
            in_c1, in_c2 = st.columns(2)
            with in_c1:
                air_temp_c = st.number_input(
                    "Suhu Udara (°C)",
                    min_value=10.0,
                    max_value=60.0,
                    step=0.1,
                    key="air_temp_c",
                )
                rpm = st.number_input(
                    "Kecepatan Rotasi (RPM)",
                    min_value=500,
                    max_value=3500,
                    step=10,
                    key="rpm",
                )
                tool_wear = st.number_input(
                    "Keausan Alat (menit)",
                    min_value=0,
                    max_value=300,
                    step=5,
                    key="tool_wear",
                )
            with in_c2:
                process_temp_c = st.number_input(
                    "Suhu Proses (°C)",
                    min_value=15.0,
                    max_value=80.0,
                    step=0.1,
                    key="process_temp_c",
                )
                torque = st.number_input(
                    "Torsi (Nm)",
                    min_value=0.0,
                    max_value=100.0,
                    step=0.5,
                    key="torque",
                )

            submitted = st.form_submit_button(
                "🔍 Analisis & Prediksi Status Mesin",
                type="primary",
                use_container_width=True,
            )

    # Jalankan analisis berdasarkan input terkini (otomatis terisi saat pertama dibuka)
    result = analyze_sensor_data(
        air_temp_c=st.session_state["air_temp_c"],
        process_temp_c=st.session_state["process_temp_c"],
        rpm=st.session_state["rpm"],
        torque=st.session_state["torque"],
        tool_wear=st.session_state["tool_wear"],
    )

    if submitted:
        st.session_state["history"].insert(
            0,
            {
                "Waktu": datetime.now().strftime("%H:%M:%S"),
                "Suhu Udara (°C)": result["air_temp_c"],
                "Suhu Proses (°C)": result["process_temp_c"],
                "RPM": result["rpm"],
                "Torsi (Nm)": result["torque"],
                "Keausan (min)": result["tool_wear"],
                "Probabilitas Rusak (%)": round(result["prob_failure"] * 100, 2),
                "Status": "RISIKO KERUSAKAN" if result["pred"] == 1 else "AMAN",
            },
        )

    with col_right:
        st.subheader("🩺 Hasil Diagnostik Sistem")

        with st.container(border=True):
            if result["pred"] == 1:
                main_warning = (
                    f"PERINGATAN: {result['hints'][0]}"
                    if result["hints"]
                    else "PERINGATAN: Risiko Kerusakan Mesin Tinggi"
                )
                st.error(f"🚨 **{main_warning}**")
            else:
                st.success("✅ **AMAN — Kondisi Mesin Milling Normal**")

            m1, m2, m3 = st.columns(3)
            m1.metric(
                "Probabilitas Rusak",
                f"{result['prob_failure'] * 100:.2f}%",
                delta="Perlu Perawatan" if result["pred"] == 1 else "Stabil",
                delta_color="inverse" if result["pred"] == 1 else "normal",
            )
            m2.metric(
                "Daya Mekanik",
                f"{result['power_w']:.0f} W",
                delta="Ideal (3.5k–9k W)" if 3500 <= result["power_w"] <= 9000 else "Di Luar Ideal",
                delta_color="normal" if 3500 <= result["power_w"] <= 9000 else "inverse",
            )
            m3.metric(
                "Selisih Suhu (ΔT)",
                f"{result['temp_diff']:.1f} °C",
                delta="Pendinginan Baik" if result["temp_diff"] >= 8.6 else "ΔT Rendah",
                delta_color="normal" if result["temp_diff"] >= 8.6 else "inverse",
            )

            st.caption("Tingkat Risiko Kegagalan:")
            st.progress(min(max(result["prob_failure"], 0.0), 1.0))

            if result["pred"] == 0 and result["prob_failure"] >= 0.25:
                st.info(
                    "Catatan: Status masih tergolong normal, namun probabilitas risiko mulai meningkat. "
                    "Disarankan pemantauan berkala."
                )

            if result["hints"]:
                st.warning(
                    "**Indikasi Anomali Terdeteksi:**\n"
                    + "\n".join(f"- {h}" for h in result["hints"])
                )

            box_class = "action-card-danger" if result["pred"] == 1 else "action-card"
            actions_html = "".join(f"<li>{act}</li>" for act in result["actions"])
            st.markdown(
                f"""
                <div class="{box_class}">
                    <b>🛠️ Rekomendasi Tindakan Teknisi:</b>
                    <ul style="margin: 0.35rem 0 0 1.1rem; padding: 0;">
                        {actions_html}
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander("📋 Detail Parameter Terkirim ke Model (Satuan Kelvin & SI)", expanded=False):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Suhu Udara (K)": round(result["air_temp_k"], 2),
                            "Suhu Proses (K)": round(result["process_temp_k"], 2),
                            "ΔT (°C)": round(result["temp_diff"], 2),
                            "RPM": result["rpm"],
                            "Torsi (Nm)": result["torque"],
                            "Daya (W)": round(result["power_w"], 1),
                            "Keausan (min)": result["tool_wear"],
                        }
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

# ------------------------------------------------------------------------------
# TAB 2: PREDIKSI MASSAL VIA UPLOAD CSV
# ------------------------------------------------------------------------------
with tab_batch:
    st.subheader("📂 Prediksi Batch dari File CSV")
    st.write(
        "Unggah file `.csv` berisi beberapa data pembacaan sensor mesin milling sekaligus. "
        "Sistem otomatis mengenali format nama kolom pendek (`air_temp`, `process_temp`, `rpm`, `torque`, `tool_wear`) "
        "maupun format asli dataset AI4I 2020 (`Air temperature [K]`, dll.)."
    )

    sample_csv_df = pd.DataFrame(
        [
            {"air_temp_c": 25.0, "process_temp_c": 35.5, "rpm": 1550, "torque": 38.0, "tool_wear": 45},
            {"air_temp_c": 30.5, "process_temp_c": 38.0, "rpm": 1320, "torque": 56.0, "tool_wear": 120},
            {"air_temp_c": 28.0, "process_temp_c": 37.5, "rpm": 1350, "torque": 64.0, "tool_wear": 220},
        ]
    )

    dl_col1, dl_col2 = st.columns([1, 2])
    with dl_col1:
        st.download_button(
            "📥 Download Template CSV Contoh",
            data=sample_csv_df.to_csv(index=False).encode("utf-8"),
            file_name="template_sensor_milling.csv",
            mime="text/csv",
            use_container_width=True,
        )

    uploaded_csv = st.file_uploader("Pilih file CSV data sensor", type=["csv"])

    if uploaded_csv is not None:
        try:
            raw_df = pd.read_csv(uploaded_csv)
            work_df = raw_df.copy()

            # Mapping otomatis jika pengguna upload format asli AI4I 2020
            ai4i_rename = {
                "Air temperature [K]": "air_temp",
                "Process temperature [K]": "process_temp",
                "Rotational speed [rpm]": "rpm",
                "Torque [Nm]": "torque",
                "Tool wear [min]": "tool_wear",
                "air_temp_c": "air_temp",
                "process_temp_c": "process_temp",
            }
            work_df = work_df.rename(columns=ai4i_rename)

            missing_cols = [c for c in features if c not in work_df.columns]
            if missing_cols:
                st.error(
                    f"Kolom berikut tidak ditemukan di file CSV: `{missing_cols}`. "
                    "Gunakan template CSV atau pastikan 5 kolom sensor tersedia."
                )
            else:
                model_input = work_df[features].copy()
                # Jika suhu masih dalam Celcius (< 150), otomatis konversi ke Kelvin
                if model_input["air_temp"].median() < 150:
                    model_input["air_temp"] = model_input["air_temp"] + 273.15
                if model_input["process_temp"].median() < 150:
                    model_input["process_temp"] = model_input["process_temp"] + 273.15

                scaled_batch = scaler.transform(model_input)
                preds = model.predict(scaled_batch)
                probs = model.predict_proba(scaled_batch)[:, 1]

                output_df = raw_df.copy()
                output_df["Probabilitas_Rusak (%)"] = (probs * 100).round(2)
                output_df["Prediksi_Status"] = np.where(preds == 1, "RISIKO KERUSAKAN", "AMAN")

                total_rows = len(output_df)
                total_fail = int((preds == 1).sum())
                total_ok = total_rows - total_fail

                b1, b2, b3 = st.columns(3)
                b1.metric("Total Data Dianalisis", f"{total_rows} baris")
                b2.metric("Kondisi Aman", f"{total_ok} mesin")
                b3.metric("Potensi Kerusakan", f"{total_fail} mesin", delta_color="inverse")

                st.dataframe(output_df, use_container_width=True)
                st.download_button(
                    "💾 Download Hasil Prediksi (.csv)",
                    data=output_df.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_prediksi_milling.csv",
                    mime="text/csv",
                    type="primary",
                )
        except Exception as exc:
            st.error(f"Gagal memproses file CSV: {exc}")

# ------------------------------------------------------------------------------
# TAB 3: ANALISIS FITUR (XAI) & RIWAYAT SIMULASI
# ------------------------------------------------------------------------------
with tab_xai:
    xai_col1, xai_col2 = st.columns([1.1, 1.0], gap="large")

    with xai_col1:
        st.subheader(f"🧠 Pengaruh Fitur Sensor ({model_name})")
        st.caption(
            "Menunjukkan seberapa besar kontribusi masing-masing sensor dalam menentukan keputusan prediksi kerusakan."
        )
        if hasattr(model, "feature_importances_"):
            label_map = {
                "air_temp": "Suhu Udara",
                "process_temp": "Suhu Proses",
                "rpm": "Kecepatan Rotasi (RPM)",
                "torque": "Torsi (Nm)",
                "tool_wear": "Keausan Alat (min)",
            }
            imp_df = (
                pd.DataFrame(
                    {
                        "Parameter Sensor": [label_map.get(f, f) for f in features],
                        "Tingkat Pengaruh": model.feature_importances_,
                    }
                )
                .sort_values("Tingkat Pengaruh", ascending=False)
                .set_index("Parameter Sensor")
            )
            st.bar_chart(imp_df, color="#1e3a8a")
        else:
            st.info("Arsitektur model terpilih tidak menyediakan atribut feature_importances_ langsung.")

    with xai_col2:
        st.subheader("🕒 Riwayat Pengujian Sesi Ini")
        st.caption("Setiap kali Anda menekan tombol 'Analisis & Prediksi Status Mesin', hasilnya tercatat di sini.")
        if st.session_state["history"]:
            hist_df = pd.DataFrame(st.session_state["history"])
            st.dataframe(hist_df, use_container_width=True, hide_index=True)
            if st.button("🗑️ Bersihkan Riwayat"):
                st.session_state["history"] = []
                st.rerun()
        else:
            st.info(
                "Belum ada riwayat pengujian tersimpan. Buka tab **Monitoring & Prediksi Real-Time** "
                "lalu klik **Analisis & Prediksi Status Mesin** untuk mulai mencatat hasil."
            )
