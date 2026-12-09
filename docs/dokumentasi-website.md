# 🖥️ Dokumentasi Website — Predictive Maintenance Mesin Milling (AI4I 2020)

**Live Demo Aplikasi:** [predictivemaintenancemesinmilling.streamlit.app](https://predictivemaintenancemesinmilling.streamlit.app)  
**Tim Penyusun:** Sunu (063) & Ramon (062) — Teknik Mesin, Universitas Udayana

---

## 1. Halaman Utama & Tab Monitoring Real-Time

Halaman utama menampilkan *hero banner* informasi sistem, **Panel Informasi Sistem** pada *sidebar* kiri (metrik evaluasi model **XGBoost**: F1-Score `0.651`, ROC-AUC `0.973`, Recall `0.809`, Precision `0.545`, serta batas aman parameter sensor), dan antarmuka **Monitoring Real-Time**:

- **Simulasi Cepat (Preset):** Pengujian skenario instan untuk kondisi *Normal*, *Panas*, dan *Keausan*.
- **Input Parameter Sensor:** Form input 5 sensor utama (*Suhu Udara*, *Suhu Proses*, *Kecepatan Rotasi*, *Torsi*, dan *Keausan Alat*) dengan konversi otomatis satuan Celcius (°C) ke Kelvin (K).
- **Hasil Diagnostik Sistem:** Menampilkan status kesehatan mesin (*AMAN* / *PERINGATAN*), probabilitas kerusakan, daya mekanik (W), selisih suhu ($\Delta T$), serta kotak rekomendasi tindakan teknisi.

<img width="850" alt="Tab Monitoring Real-Time" src="https://github.com/user-attachments/assets/da9cedf5-eedf-4d71-af21-0a59689d3b0a" />

---

## 2. Tab Prediksi Massal (Batch CSV)

Fitur untuk menganalisis banyak baris data sensor mesin milling sekaligus dalam satu kali unggah file `.csv`:

- **Download Template CSV Contoh:** Menyediakan format standar kolom sensor siap pakai.
- **Auto-Deteksi Format Kolom & Satuan:** Mendukung nama kolom pendek maupun format asli dataset AI4I 2020, serta mengunduh kembali hasil prediksi lengkap dengan persentase risiko.

<img width="850" alt="Tab Prediksi Massal CSV" src="https://github.com/user-attachments/assets/0a04599f-b86a-47d4-9323-fbf8d80a358e" />

---

## 3. Tab Analisis Fitur (XAI) & Riwayat Pengujian

Menyediakan transparansi keputusan model *Machine Learning* (*Explainable AI*) dan pencatatan aktivitas pengujian selama sesi berlangsung:

- **Pengaruh Fitur Sensor (XGBoost):** Grafik batang tingkat kontribusi masing-masing sensor dalam menentukan prediksi kerusakan.
- **Riwayat Pengujian Sesi Ini:** Tabel log otomatis setiap kali pengguna menjalankan analisis prediksi pada tab *Monitoring Real-Time*.

<img width="850" alt="Tab Analisis Fitur XAI" src="https://github.com/user-attachments/assets/912b754e-92ce-4bac-a02d-b2e18971d81e" />

---

## 4. Tab Mengenal Mesin Milling & SOP Perawatan

### A. Prinsip Kerja Mesin Milling & Skema 5 Titik Sensor
Menjelaskan mekanisme penyayatan benda kerja menggunakan pahat putar (*rotary multi-tooth cutter*), urgensi *predictive maintenance*, serta diagram skema mesin milling vertikal beserta 5 titik pembacaan sensor standar AI4I 2020.

<img width="850" alt="Skema Mesin Milling dan 5 Titik Sensor" src="https://github.com/user-attachments/assets/3db10b00-2436-4a03-82b1-75f66bdbe413" />

### B. 5 Mode Kegagalan & Panduan SOP Maintenance
Merangkum 5 klasifikasi kegagalan fisik standar dataset AI4I 2020 (**TWF**, **HDF**, **PWF**, **OSF**, dan **RNF**) beserta jadwal *preventive maintenance* (harian & mingguan) dan matriks tindakan teknisi berdasarkan gejala sensor.

<img width="850" alt="5 Mode Kegagalan dan SOP Maintenance" src="https://github.com/user-attachments/assets/49c2f5c7-2bdd-4274-9fb4-bfa898ff2d40" />
