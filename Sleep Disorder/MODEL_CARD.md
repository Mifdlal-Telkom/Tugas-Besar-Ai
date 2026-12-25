# Kartu Model — Klasifikasi Gangguan Tidur dengan KNN dan GA

## Tujuan penggunaan
Proyek akademik ini membandingkan algoritma K-Nearest Neighbors (KNN) Dasar dengan KNN yang dioptimalkan menggunakan Algoritma Genetika (GA). GA digunakan untuk memilih fitur dan menentukan nilai K.

## Cakupan eksperimen
- **Onidra:** klasifikasi empat kategori pada kolom `Doctor Opinion Insomnia`.
- **Kesehatan dan Gaya Hidup Tidur:** klasifikasi tiga kategori `None`, `Insomnia`, dan `Sleep Apnea` pada dataset yang dokumentasi publiknya menyebut data sintetis/fiktif.

Kedua dataset dianalisis secara terpisah. Skor antardataset tidak digunakan sebagai perbandingan langsung.

## Data yang digunakan
- **Onidra:** 10.008 baris data survei. Menurut halaman Mendeley, pengumpulan data dilakukan pada 2022–2024. Label target merupakan anotasi klinisi yang berkaitan dengan ISI, HAM-A, dan indikator perilaku.
- **Kesehatan dan Gaya Hidup Tidur:** 374 baris. Dokumentasi publik menyebut data sintetis/fiktif. Terdapat profil prediktor berulang sehingga pembagian data dan validasi silang menggunakan pengelompokan profil.

## Upaya pencegahan kebocoran data
- Kolom identitas tidak digunakan sebagai fitur.
- Pada Onidra, butir ISI, HAM, AD, dan opini kecemasan dikeluarkan dari fitur agar model tidak sekadar mempelajari kembali instrumen yang berkaitan dengan penetapan label.
- Imputasi, encoding, dan scaling diletakkan di dalam pipeline validasi silang.
- Pencarian nilai K dan optimasi GA hanya menggunakan data latih.
- Data uji disimpan terpisah dan hanya dipakai untuk evaluasi akhir.
- Dataset Kesehatan dan Gaya Hidup Tidur menggunakan pembagian data dan validasi silang berbasis kelompok untuk profil prediktor yang sama.

## Metrik evaluasi
Program menghitung akurasi, presisi makro, recall makro, F1 makro, laporan klasifikasi, dan matriks konfusi.

## Batasan
- Model Onidra memprediksi kategori label dari fitur demografi, kebiasaan, tidur, dan komorbiditas yang tersedia. Model tidak menggantikan pemeriksaan atau diagnosis klinis.
- Dataset Kesehatan dan Gaya Hidup Tidur bersifat sintetis menurut dokumentasi publik, sehingga tidak mendukung klaim performa klinis untuk Sleep Apnea.
- Performa pada kedua dataset tidak dapat dibandingkan secara langsung karena sumber, fitur, populasi, dan konstruksi label berbeda.
- Hasil eksperimen harus direplikasi, diperiksa, dan ditinjau sebelum digunakan dalam laporan ilmiah.
- Skor maksimum `predict_proba` merupakan keluaran model dan bukan probabilitas klinis yang telah dikalibrasi.

## Penggunaan yang tidak diperbolehkan
Model tidak dimaksudkan untuk diagnosis, skrining klinis, penentuan terapi, keputusan asuransi, atau keputusan medis lainnya.
