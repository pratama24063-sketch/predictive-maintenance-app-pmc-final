[readme_predictive_maintenance_ai.md](https://github.com/user-attachments/files/35974442/readme_predictive_maintenance_ai.md)
# ⚙️ Sistem Prediksi Kerusakan Mesin (Predictive Maintenance AI)

Aplikasi web interaktif berbasis **Streamlit** dan **Machine Learning** untuk mendeteksi potensi kerusakan mesin industri secara *real-time* berdasarkan pembacaan sensor operasional. Model dilatih menggunakan **AI4I 2020 Predictive Maintenance Dataset** dengan penanganan *class imbalance* menggunakan **SMOTE**.

---

## ✨ Fitur Utama

- **Prediksi Real-Time:** Mengklasifikasikan kondisi mesin (*Normal* atau *Berisiko Rusak*) beserta probabilitas kerusakannya.
- **Simulasi Cepat (Preset):** Tersedia tombol preset untuk menguji skenario *Kondisi Normal*, *Risiko Panas*, serta *Keausan & Beban*.
- **Konversi Suhu Otomatis:** Input suhu udara dan suhu proses dalam **Celcius (°C)** otomatis dikonversi ke **Kelvin (K)** agar sesuai dengan skala model.
- **Indikasi Penyebab Kerusakan:** Memberikan catatan indikasi awal (seperti risiko *overheat*, keausan alat $\ge 200$ menit, atau beban torsi/daya mekanik tidak ideal).
- **Transparansi Performa Model:** Menampilkan metrik evaluasi model terpilih (**F1-Score**, **Recall**, **Precision**, dan **ROC-AUC**).

---

## 📁 Struktur Folder

Pastikan susunan file di dalam repositori atau folder lokal kamu seperti berikut:

```text
project-predictive-maintenance/
├── app.py                               # Kode utama aplikasi Streamlit
├── predictive_maintenance_model.joblib  # File model, scaler, fitur, dan metrik
├── requirements.txt                     # Daftar library Python yang dibutuhkan
├── .gitignore                           # Daftar file/folder yang diabaikan Git
├── README.md                            # Dokumentasi proyek
└── .streamlit/
    └── config.toml                      # Konfigurasi tema & server Streamlit (opsional)
```

---

## 📊 Fitur Sensor yang Digunakan

Model menerima 5 parameter sensor utama:
1. **Air temperature** — Suhu udara sekitar (°C $\rightarrow$ K)
2. **Process temperature** — Suhu proses mesin (°C $\rightarrow$ K)
3. **Rotational speed** — Kecepatan rotasi (RPM)
4. **Torque** — Torsi beban mesin (Nm)
5. **Tool wear** — Tingkat keausan alat (menit)

---

## 💻 Cara Menjalankan di Lokal

1. **Siapkan folder proyek** yang sudah berisi `app.py`, `predictive_maintenance_model.joblib`, dan `requirements.txt`.
2. *(Opsional tapi disarankan)* Buat dan aktifkan *virtual environment*:
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate
   ```
3. **Instal seluruh dependensi:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Jalankan aplikasi Streamlit:**
   ```bash
   streamlit run app.py
   ```
5. Buka browser dan akses alamat lokal yang muncul di terminal (biasanya `http://localhost:8501`).

---

## 🚀 Cara Deploy ke Streamlit Community Cloud

1. Upload seluruh file proyek (sesuai struktur folder di atas) ke repositori **GitHub**.
2. Buka [share.streamlit.io](https://share.streamlit.io/) dan login menggunakan akun GitHub kamu.
3. Klik **New app**, lalu pilih:
   - **Repository:** repositori proyek kamu
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Klik **Deploy!** dan tunggu proses instalasi selesai.

---

## ⚠️ Catatan Penting

Jika muncul *error* saat memuat file `predictive_maintenance_model.joblib` ketika *deploy*, pastikan versi library (`scikit-learn`, `xgboost`, `joblib`, `numpy`, `pandas`) di dalam `requirements.txt` disesuaikan dengan versi yang digunakan saat *training* di Google Colab.
