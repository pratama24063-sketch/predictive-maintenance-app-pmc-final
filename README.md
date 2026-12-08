# ⚙️ Predictive Maintenance Mesin Milling (AI4I 2020)

Aplikasi web interaktif berbasis **Streamlit** dan **Machine Learning (XGBoost)** untuk mendeteksi dini potensi kegagalan proses pada mesin milling (*mesin frais*) industri secara *real-time* maupun massal (*batch CSV*).

Model dilatih menggunakan **[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)** dengan penanganan ketidakseimbangan kelas (*class imbalance*) menggunakan **SMOTE**.

---

## 👨‍🎓 Informasi Proyek Akademik

- **Mata Kuliah:** Pembelajaran Mesin Cerdas (PMC) — Teknik Mesin, Universitas Udayana
- **Tim Pengembang:** Rafly Sunu Pratama (240531063) & Ramon HOTpahala Purba (2405531062)
- **Repositori:** `predictive-maintenance-app-pmc-final`

---

## ✨ Fitur Utama Aplikasi

1. **🎛️ Monitoring & Prediksi Real-Time:**
   - Klasifikasi status kesehatan mesin (*Aman* vs *Risiko Kerusakan*) lengkap dengan persentase probabilitas kegagalan.
   - Simulasi cepat (*Preset*) untuk menguji skenario **Normal**, **Risiko Panas**, dan **Keausan & Beban**.
   - Auto-konversi input suhu dari **Celcius (°C)** ke **Kelvin (K)** serta kalkulasi otomatis **Daya Mekanik (Watt)** dan **Selisih Suhu ($\Delta T$)**.
   - Rekomendasi tindakan perawatan konkret untuk teknisi berdasarkan anomali yang terdeteksi.
2. **📂 Prediksi Massal (Upload CSV):**
   - Mendukung unggah file `.csv` berisi banyak baris data sensor sekaligus (tersedia template contoh dan tombol unduh hasil prediksi).
3. **📈 Analisis Fitur (XAI) & Riwayat Simulasi:**
   - Visualisasi *Feature Importance* dari model untuk melihat pengaruh masing-masing sensor terhadap keputusan prediksi, disertai log riwayat pengujian selama sesi berlangsung.
4. **📘 Mengenal Mesin Milling & SOP Perawatan:**
   - Skema komponen mesin milling vertikal dan titik 5 sensor AI4I 2020, penjelasan 5 mode kegagalan (*TWF, HDF, PWF, OSF, RNF*), serta panduan jadwal *preventive maintenance*.
5. **🤖 Otomasi Keep-Alive (GitHub Actions):**
   - Dilengkapi *cron job* terjadwal pada `.github/workflows/keep_alive.yml` untuk menjaga aplikasi Streamlit tetap aktif.

---

## 📁 Struktur Repositori & Alur Pengerjaan

Susunan folder di dalam repositori ini mencerminkan alur kerja lengkap mulai dari eksplorasi data hingga *deployment*:

```text
predictive-maintenance-app-pmc-final/
├── .devcontainer/                         # Konfigurasi environment container pengembangan
├── .github/
│   └── workflows/
│       └── keep_alive.yml                 # Cron job otomatis menjaga server Streamlit tetap aktif
├── .streamlit/
│   └── config.toml                        # Pengaturan tema warna & konfigurasi server Streamlit
├── dataset/                               # Dataset AI4I 2020 yang digunakan untuk pelatihan
├── notebooks/                             # Notebook Google Colab (EDA, preprocessing, SMOTE, & training)
├── app.py                                 # Kode utama dashboard web interaktif Streamlit
├── predictive_maintenance_model.joblib    # Artefak model terlatih, scaler, daftar fitur, & metrik
├── requirements.txt                       # Daftar dependensi library Python
└── README.md                              # Dokumentasi proyek
```

---

## 📊 Parameter Sensor & Mode Kegagalan

Model menerima **5 parameter sensor operasional** utama:
1. **Air temperature** — Suhu udara ruang sekitar (°C $\rightarrow$ K)
2. **Process temperature** — Suhu proses pemotongan/gesekan (°C $\rightarrow$ K)
3. **Rotational speed** — Kecepatan putaran *spindle* (RPM)
4. **Torque** — Torsi beban penyayatan (Nm)
5. **Tool wear** — Durasi keausan mata pahat (menit)

Sistem dirancang untuk mendeteksi pola dari 5 mode kegagalan fisik pada standar **AI4I 2020**:
- **TWF** (*Tool Wear Failure*) — Keausan pahat mencapai batas kritis ($\ge 200$ menit).
- **HDF** (*Heat Dissipation Failure*) — Pelepasan panas tidak efektif ($\Delta T < 8.6^\circ\text{C}$ dengan putaran rendah).
- **PWF** (*Power Failure*) — Daya mekanik di luar rentang kerja aman ($< 3.500\text{ W}$ atau $> 9.000\text{ W}$).
- **OSF** (*Overstrain Failure*) — Beban berlebih akibat kombinasi keausan pahat tinggi dan torsi besar.
- **RNF** (*Random Failures*) — Gangguan acak non-deterministik selama proses operasi.

---

## 💻 Cara Menjalankan di Komputer Lokal

1. **Clone repositori ini** dan masuk ke direktorinya:
   ```bash
   git clone https://github.com/pratama24063-sketch/predictive-maintenance-app-pmc-final.git
   cd predictive-maintenance-app-pmc-final
   ```
2. *(Opsional)* Buat dan aktifkan *virtual environment*:
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate
   ```
3. **Instal seluruh library yang diperlukan:**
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

1. Pastikan seluruh file (`app.py`, `predictive_maintenance_model.joblib`, `requirements.txt`, dan `.streamlit/config.toml`) sudah terunggah ke repositori **GitHub**.
2. Buka [share.streamlit.io](https://share.streamlit.io/) dan masuk menggunakan akun GitHub.
3. Klik **New app**, lalu pilih:
   - **Repository:** `pratama24063-sketch/predictive-maintenance-app-pmc-final`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Klik **Deploy!** dan tunggu hingga aplikasi selesai dimuat.

---

## ⚠️ Catatan Kompatibilitas

Apabila terjadi *error* saat memuat `predictive_maintenance_model.joblib` setelah pembaruan library, pastikan versi `scikit-learn`, `xgboost`, `joblib`, `numpy`, dan `pandas` pada `requirements.txt` selaras dengan versi yang tercatat di dalam *notebook* pelatihan pada folder `notebooks/`.
