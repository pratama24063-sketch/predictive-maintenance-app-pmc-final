from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Predictive Maintenance AI",
    page_icon="⚙️",
    layout="centered",
)

MODEL_PATH = Path(__file__).parent / "predictive_maintenance_model.joblib"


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
        "air_temp_c": 25.0,
        "process_temp_c": 35.5,
        "rpm": 1550,
        "torque": 38.0,
        "tool_wear": 45,
    },
    "overheat": {
        "air_temp_c": 30.5,
        "process_temp_c": 38.0,
        "rpm": 1320,
        "torque": 56.0,
        "tool_wear": 120,
    },
    "wear": {
        "air_temp_c": 28.0,
        "process_temp_c": 37.5,
        "rpm": 1350,
        "torque": 64.0,
        "tool_wear": 220,
    },
}

# Inisialisasi nilai default form
for k, v in PRESETS["normal"].items():
    if k not in st.session_state:
        st.session_state[k] = v


def apply_preset(preset_key: str) -> None:
    for k, v in PRESETS[preset_key].items():
        st.session_state[k] = v


st.title("⚙️ Predictive Maintenance Mesin Milling (AI4I 2020)"), (anchor=False)
st.caption(
    f"Model klasifikasi berbasis Machine Learning ({model_name}) untuk deteksi dini "
    "kegagalan proses milling — Sumber dataset: "
    "[AI4I 2020 Predictive Maintenance (UCI)]"
    "(https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)"
)
    f"Berbasis AI ({model_name}) — Masukkan pembacaan sensor operasional untuk "
    "mendeteksi potensi kegagalan mesin secara real-time."
)

# Tombol simulasi cepat
st.subheader("Simulasi Cepat (Opsional)")
col_p1, col_p2, col_p3 = st.columns(3)
col_p1.button(
    "✅ Kondisi Normal",
    use_container_width=True,
    on_click=apply_preset,
    args=("normal",),
)
col_p2.button(
    "🔥 Risiko Panas",
    use_container_width=True,
    on_click=apply_preset,
    args=("overheat",),
)
col_p3.button(
    "⚠️ Keausan & Beban",
    use_container_width=True,
    on_click=apply_preset,
    args=("wear",),
)

# Form input sensor mesin
st.subheader("Input Parameter Sensor")
with st.form("sensor_form"):
    col1, col2 = st.columns(2)
    with col1:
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
    with col2:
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
        "🔍 Prediksi Status Mesin",
        type="primary",
        use_container_width=True,
    )

if submitted:
    # Konversi suhu Celcius ke Kelvin agar sesuai dengan dataset AI4I 2020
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

    st.divider()
    st.subheader("Hasil Analisis Sistem")

    # Indikasi penyebab berbasis pola fisika dataset AI4I 2020
    power_w = torque * rpm * 2 * 3.14159265 / 60
    temp_diff = process_temp_c - air_temp_c
    hints = []
    if temp_diff < 8.6 and rpm < 1380:
        hints.append("Risiko Mesin Panas (selisih suhu rendah & RPM turun)")
    if tool_wear >= 200:
        hints.append("Keausan alat mendekati/melewati batas kritis (>= 200 menit)")
    if torque >= 55 or power_w > 9000 or power_w < 3500:
        hints.append(f"Beban torsi/daya mekanik tidak ideal ({power_w:.0f} W)")

    if pred == 1:
        main_warning = (
            f"PERINGATAN: {hints[0]}"
            if hints
            else "PERINGATAN: Risiko Kerusakan Mesin Tinggi"
        )
        st.error(f"🚨 **{main_warning}**")
        st.metric(
            "Probabilitas Kerusakan",
            f"{prob_failure * 100:.2f}%",
            delta="Perlu Perawatan Preventif",
            delta_color="inverse",
        )
        st.progress(min(max(prob_failure, 0.0), 1.0))
        if hints:
            st.warning(
                "**Indikasi yang terdeteksi:**\n"
                + "\n".join(f"- {h}" for h in hints)
            )
    else:
        st.success("✅ **AMAN — Kondisi Mesin Normal**")
        st.metric(
            "Probabilitas Kerusakan",
            f"{prob_failure * 100:.2f}%",
            delta="Operasional Stabil",
        )
        st.progress(min(max(prob_failure, 0.0), 1.0))
        if prob_failure >= 0.25:
            st.info(
                "Catatan: Status masih normal, namun probabilitas risiko mulai "
                "meningkat. Disarankan pemantauan berkala."
            )

    with st.expander("📋 Detail Parameter Terkirim (Format Model)"):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Suhu Udara (K)": round(air_temp_k, 2),
                        "Suhu Proses (K)": round(process_temp_k, 2),
                        "Selisih Suhu (°C)": round(temp_diff, 2),
                        "RPM": rpm,
                        "Torsi (Nm)": torque,
                        "Daya (W)": round(power_w, 1),
                        "Keausan (min)": tool_wear,
                    }
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

# Informasi performa model dari hasil evaluasi
if metrics:
    with st.expander("ℹ️ Informasi & Performa Model"):
        st.write(f"**Arsitektur Terpilih:** {model_name}")
        m_cols = st.columns(4)
        m_cols[0].metric("F1-Score", f"{metrics.get('F1-Score', 0):.3f}")
        m_cols[1].metric("Recall", f"{metrics.get('Recall', 0):.3f}")
        m_cols[2].metric("Precision", f"{metrics.get('Precision', 0):.3f}")
        m_cols[3].metric("ROC-AUC", f"{metrics.get('ROC-AUC', 0):.3f}")
