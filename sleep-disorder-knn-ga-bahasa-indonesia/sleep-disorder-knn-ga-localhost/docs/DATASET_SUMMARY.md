# Ringkasan Pemeriksaan Dataset

Dokumen ini merangkum pemeriksaan langsung terhadap dua berkas dataset yang disertakan dalam paket proyek. Jumlah baris, kolom, dan distribusi kelas berikut merujuk pada berkas yang ada di dalam paket ini.

## 1. Dataset Onidra — Insomnia

- **Berkas:** `data/raw/insomnia/Onidra_Raw_Dataset.xlsx`.
- **Ukuran:** 10.008 baris dan 54 kolom.
- **Kolom target:** `Doctor Opinion Insomnia`.
- **Distribusi kelas target:**

| Kelas target | Jumlah data |
|---|---:|
| Moderate insomnia | 3.752 |
| Subthreshold insomnia | 3.032 |
| Severe insomnia | 2.058 |
| No insomnia | 1.166 |

- Setelah kolom target, ID, opini kecemasan, dan butir ISI/HAM/AD tertentu dikeluarkan, tersedia 17 kolom prediktor untuk eksperimen.
- Empat kategori label dipertahankan sesuai isi berkas sumber.
- Data berupa survei terstruktur dengan anotasi klinisi, bukan sinyal polysomnography (PSG).
- Halaman Mendeley menyebut 10.008 partisipan, periode pengumpulan 30 Juni 2022–21 Oktober 2024, serta penggunaan ISI dan HAM-A.

**Sumber:** https://data.mendeley.com/datasets/sg2whyws4h/2  
**DOI:** `10.17632/sg2whyws4h.2`

## 2. Dataset Kesehatan dan Gaya Hidup Tidur

- **Berkas:** `data/raw/sleep_lifestyle/Sleep_health_and_lifestyle_dataset.csv`.
- **Ukuran:** 374 baris dan 13 kolom.
- **Kolom target:** `Sleep Disorder`.
- **Distribusi kelas target:**

| Kelas target | Jumlah data |
|---|---:|
| None | 219 |
| Sleep Apnea | 78 |
| Insomnia | 77 |

- Kolom `Person ID` dikeluarkan dari fitur prediktor.
- Kolom `Blood Pressure` dipisahkan menjadi dua fitur numerik, yaitu `Systolic_BP` dan `Diastolic_BP`.
- Pemuat data menghasilkan 12 kolom prediktor sebelum seleksi fitur oleh GA.
- Dokumentasi publik menyebut dataset ini sintetis/fiktif. Jangan menyebut 374 baris ini sebagai hasil pemeriksaan terhadap 374 pasien nyata.

**Sumber dataset:** https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset  
**Dokumentasi status sintetis:** https://github.com/grascya/Sleep-Health_-Lifestyle-Dataset

## 3. Pemeriksaan profil berulang pada dataset Kesehatan dan Gaya Hidup Tidur

Pemeriksaan berdasarkan seluruh fitur prediktor setelah penghapusan ID dan pemisahan tekanan darah menghasilkan:

- 374 baris data.
- 109 profil prediktor unik.
- 22 profil identik yang memiliki lebih dari satu label target.

Profil prediktor yang sama dikelompokkan agar tidak tersebar antara data latih dan data uji maupun antarbagian validasi silang. Proyek menggunakan `StratifiedGroupKFold` dengan pengenal kelompok yang dibentuk dari hash profil prediktor.

Pengelompokan mencegah profil identik muncul pada bagian data yang berbeda, tetapi tidak memperbaiki 22 kelompok yang memiliki label bertentangan. Ketidaksesuaian tersebut tetap menjadi keterbatasan dataset.

## 4. Dampak terhadap laporan penelitian

1. Sajikan dan bahas hasil Onidra serta dataset Kesehatan dan Gaya Hidup Tidur secara terpisah.
2. Jangan mengklaim hasil dataset Kesehatan dan Gaya Hidup Tidur sebagai validasi klinis deteksi Sleep Apnea.
3. Jangan membandingkan skor antardataset seolah-olah kualitas label dan tingkat kesulitannya setara.
4. Jelaskan bahwa Onidra merupakan klasifikasi label insomnia dari survei dan anotasi klinisi, bukan klasifikasi sinyal PSG.
5. Hasil aplikasi bukan diagnosis medis.
