# ⚙️ Predictive Maintenance Mesin Milling (AI4I 2020)

[![Buka Website](https://img.shields.io/badge/🌐_Live_Website-Streamlit-FF4B4B?style=for-the-badge)](https://predictivemaintenancemesinmilling.streamlit.app)
[![Dokumentasi Website](https://img.shields.io/badge/🖥️_Dokumentasi-Website-1e3a8a?style=for-the-badge)](docs/dokumentasi-website.md)
[![Dokumentasi Kerpok](https://img.shields.io/badge/👥_Dokumentasi-Kerja_Kelompok-0284c7?style=for-the-badge)](docs/dokumentasi-kerpok.md)
[![Notebook Training](https://img.shields.io/badge/📓_Google_Colab-Training_Model-F9AB00?style=for-the-badge)](notebooks/)

Aplikasi web interaktif berbasis **Streamlit** dan **Machine Learning (XGBoost)** untuk mendeteksi dini potensi kegagalan proses pada mesin milling (*mesin frais*) industri secara *real-time* maupun massal (*batch CSV*).

Model dilatih menggunakan **[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)** dengan penanganan ketidakseimbangan kelas (*class imbalance*) menggunakan **SMOTE**.

---

## 👨‍🎓 Informasi Proyek Akademik

- **Mata Kuliah:** Pembelajaran Mesin Cerdas (PMC) — Teknik Mesin, Universitas Udayana
- **Tim Pengembang:** Rafly Sunu Pratama (240531063) & Ramon HOTpahala Purba (2405531062)
- **Repositori:** `predictive-maintenance-app-pmc-final`

---

## 📑 Navigasi Cepat & Dokumentasi Proyek

| Halaman / Folder | Tautan Langsung | Keterangan Isi |
| :--- | :--- | :--- |
| **🖥️ Dokumentasi Website** | [**Buka `docs/dokumentasi-website.md`**](docs/dokumentasi-website.md) | Tangkapan layar (*screenshot*) dan penjelasan lengkap seluruh fitur & 4 tab aplikasi web. |
| **👥 Dokumentasi Kerja Kelompok** | [**Buka `docs/dokumentasi-kerpok.md`**](docs/dokumentasi-kerpok.md) | Laporan progres pengerjaan kelompok dari **Minggu 1 hingga Minggu 4** beserta bukti dokumentasi. |
| **🌐 Aplikasi Web (Live Demo)** | [**predictivemaintenancemesinmilling.streamlit.app**](https://predictivemaintenancemesinmilling.streamlit.app) | Dashboard interaktif siap pakai yang ter-deploy di Streamlit Community Cloud. |
| **📓 Notebook Olah Data & Training** | [**Buka Folder `notebooks/`**](notebooks/) | Kode Google Colab berisi EDA, *preprocessing*, SMOTE, pelatihan model, dan evaluasi metrik. |
| **📂 Dataset Mentah** | [**Buka Folder `dataset/`**](dataset/) | Dataset standar industri *AI4I 2020 Predictive Maintenance* yang digunakan untuk pelatihan. |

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
├── docs/
│   ├── dokumentasi-kerpok.md              # Dokumentasi progres kerja kelompok (Week 1–4)
│   └── dokumentasi-website.md             # Dokumentasi tampilan & fitur aplikasi web
├── notebooks/                             # Notebook Google Colab (EDA, preprocessing, SMOTE, & training)
├── app.py                                 # Kode utama dashboard web interaktif Streamlit
├── predictive_maintenance_model.joblib    # Artefak model terlatih, scaler, daftar fitur, & metrik
├── requirements.txt                       # Daftar dependensi library Python
└── README.md                              # Dokumentasi proyek
```

---

## 🔄 Arsitektur Model & Workflow End-to-End

Alur kerja sistem mengintegrasikan proses pelatihan model di **Google Colab**, manajemen kode & otomasi di **GitHub**, serta inferensi interaktif pada **Streamlit Cloud** melalui 3 fase (10 lapisan pemrosesan):

<p align="center">
  <img width="880" alt="Arsitektur Model dan Workflow End-to-End.png" src="docs/Diagram_Arsitektur_Unified_End_to_End.png" />
</p>

### Ringkasan Alur Pemrosesan Data (10 Layer)

| Fase | Layer & Komponen | Proses Utama |
| :--- | :--- | :--- |
| **Fase 1: Offline Training**<br>*(Google Colab — `notebooks/`)* | **Layer 1–2:** Input & Scaling | Membaca `dataset/ai4i2020.csv` (10.000 sampel, 5 sensor utama), menghapus kolom *data leakage* (`TWF`–`RNF`), membagi data secara terstratifikasi, dan menerapkan `StandardScaler()`. |
| **Fase 1: Offline Training**<br>*(Google Colab — `notebooks/`)* | **Layer 3–4:** SMOTE & XGBoost | Menyeimbangkan kelas kegagalan minoritas (3,39%) khusus pada data latih menggunakan **SMOTE**, lalu melatih **XGBoost Classifier** (`ROC-AUC: 0,973`, `Recall: 0,809`). |
| **Fase 2: Artefak & GitHub**<br>*(Repositori `main`)* | **Layer 5–6:** Serialisasi & Otomasi | Menyimpan bundel model & *scaler* ke `predictive_maintenance_model.joblib`, lalu menghubungkannya ke GitHub bersama `app.py`, `.streamlit/config.toml`, dan *cron job* `keep_alive.yml`. |
| **Fase 3: Online Inferensi**<br>*(Streamlit Cloud — `app.py`)* | **Layer 7–8:** Input & Pra-Proses | Menerima input pengguna (°C, RPM, Nm, menit) via form *real-time*, tombol *preset*, atau unggahan *batch CSV*, lalu mengonversi suhu ke Kelvin dan menghitung daya mekanik (W) serta $\Delta T$. |
| **Fase 3: Online Inferensi**<br>*(Streamlit Cloud — `app.py`)* | **Layer 9–10:** Prediksi & SOP | Menjalankan `predict()` dan `predict_proba()` dari berkas `.joblib` untuk menampilkan status kesehatan mesin (**AMAN** / **PERINGATAN**), grafik XAI, serta rekomendasi tindakan teknisi. |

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
