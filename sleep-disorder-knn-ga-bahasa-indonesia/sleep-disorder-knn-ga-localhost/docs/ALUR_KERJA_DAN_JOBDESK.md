# Alur Kerja Proyek dan Pembagian Tugas

## 1. Alur teknis penelitian

1. Memeriksa validitas, isi, dan sumber kedua dataset.
2. Melakukan analisis eksplorasi data (EDA) secara terpisah.
3. Membagi data. Onidra menggunakan pembagian stratifikasi 80:20. Dataset Kesehatan dan Gaya Hidup Tidur menggunakan `StratifiedGroupKFold` berdasarkan kesamaan profil prediktor agar profil identik tidak tersebar antara data latih dan data uji.
4. Menjalankan preprocessing melalui `ColumnTransformer` di dalam `Pipeline`.
5. Melatih KNN Dasar dan memilih nilai K dengan `GridSearchCV` pada data latih.
6. Menjalankan KNN + GA untuk mengoptimalkan pemilihan fitur dan nilai K melalui validasi silang pada data latih.
7. Melatih ulang model terpilih menggunakan seluruh bagian data latih.
8. Mengevaluasi model satu kali pada data uji.
9. Menyimpan model, metrik, grafik, prediksi, dan ringkasan eksperimen.

## 2. Anggota 1 — Dataset, EDA, dan preprocessing

Tanggung jawab:
- Memastikan berkas dan label sesuai dokumentasi sumber.
- Memeriksa dimensi data, distribusi kelas, nilai kosong, duplikasi, dan tipe data.
- Menjelaskan setiap variabel dan target.
- Meninjau penanganan label yang kosong.
- Memvalidasi fitur `Systolic_BP` dan `Diastolic_BP` hasil pemisahan tekanan darah.
- Menyiapkan pemuat data dan pipeline preprocessing.

Berkas utama:
- `src/data.py`
- `src/preprocessing.py`
- `src/eda.py`
- `notebooks/01_EDA_Insomnia.ipynb`
- `notebooks/02_EDA_Sleep_Lifestyle.ipynb`

## 3. Anggota 2 — KNN Dasar

Tanggung jawab:
- Menjalankan pipeline preprocessing dan KNN.
- Memilih nilai K melalui `GridSearchCV`.
- Memastikan proses pencarian nilai K hanya menggunakan data latih.
- Membuat prediksi pada data uji dan melakukan evaluasi.
- Menyimpan metrik dan matriks konfusi.

Berkas utama:
- `src/models.py`
- `src/metrics.py`
- `notebooks/03_KNN_Baseline.ipynb`

## 4. Anggota 3 — Algoritma Genetika

Tanggung jawab:
- Menyusun kromosom yang terdiri dari gen biner untuk fitur dan gen indeks untuk nilai K.
- Mengimplementasikan pembentukan populasi, seleksi turnamen, uniform crossover, mutasi, dan elitisme.
- Menggunakan Macro-F1 dari validasi silang sebagai nilai fitness.
- Memilih fitur dan nilai K hanya dari data latih.
- Melatih ulang model terpilih dan menyimpan riwayat proses GA.

Berkas utama:
- `src/ga.py`
- `src/experiment.py`
- `notebooks/04_Genetic_Algorithm.ipynb`

## 5. Integrasi oleh seluruh anggota

- Menjalankan `python main.py --dataset all`.
- Membandingkan metrik KNN Dasar dan KNN + GA pada data uji yang sama untuk setiap dataset.
- Meninjau daftar fitur yang dipilih GA.
- Mendokumentasikan keterbatasan dataset sintetis Kesehatan dan Gaya Hidup Tidur.
- Memastikan semua anggota memahami algoritma, kode, dan hasil eksperimen.
- Menyelesaikan laporan, bahan presentasi, dan demonstrasi aplikasi secara bersama.

## 6. Aturan pencegahan kebocoran data

- ID peserta tidak digunakan sebagai fitur prediktor.
- Kolom `Doctor Opinion Anxiety` tidak digunakan untuk memprediksi `Doctor Opinion Insomnia`.
- Imputasi, scaling, dan encoding dipelajari di dalam pipeline pada setiap bagian data latih.
- GA dan pencarian nilai K tidak boleh menggunakan data uji.
- Pada Onidra, satu baris mewakili satu `Participant ID`.
- Pada dataset Kesehatan dan Gaya Hidup Tidur, ditemukan profil prediktor identik pada ID berbeda. Karena itu, pembagian data dan validasi silang dikelompokkan berdasarkan profil, bukan ID.
