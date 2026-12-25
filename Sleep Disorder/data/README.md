# Dataset dan Sumber Data

Dua berkas dataset disertakan di dalam folder `data/raw/` pada ZIP lokal. Lihat juga `docs/DATASET_SUMMARY.md` untuk ringkasan pemeriksaan dimensi, distribusi kelas, serta profil data berulang.

## 1. Onidra — dataset insomnia

- **Berkas:** `raw/insomnia/Onidra_Raw_Dataset.xlsx`
- **Ukuran:** 10.008 baris dan 54 kolom.
- **Target:** `Doctor Opinion Insomnia`.
- **Kategori target:** No insomnia, Subthreshold insomnia, Moderate insomnia, dan Severe insomnia.
- Halaman Mendeley menjelaskan bahwa data berasal dari 10.008 partisipan di Bangladesh dan dikumpulkan pada 30 Juni 2022–21 Oktober 2024 melalui kuesioner terstruktur yang menggunakan ISI dan HAM-A, dengan anotasi klinisi.
- Halaman Mendeley menyatakan lisensi CC BY 4.0. Cantumkan atribusi sumber dan DOI `10.17632/sg2whyws4h.2` saat menggunakan dataset.

**Sumber:** https://data.mendeley.com/datasets/sg2whyws4h/2

## 2. Kesehatan dan Gaya Hidup Tidur

- **Berkas:** `raw/sleep_lifestyle/Sleep_health_and_lifestyle_dataset.csv`
- **Ukuran:** 374 baris dan 13 kolom.
- **Target:** `Sleep Disorder`.
- **Kategori target:** None, Insomnia, dan Sleep Apnea.
- Dokumentasi publik yang ditinjau menyebut dataset ini sintetis/fiktif. Jangan menyebut data ini sebagai hasil pemeriksaan terhadap 374 pasien nyata.

**Sumber dataset:** https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset  
**Dokumentasi status sintetis:** https://github.com/grascya/Sleep-Health_-Lifestyle-Dataset

## 3. Catatan distribusi dan pengunggahan

Berkas `.xlsx` dan `.csv` mentah dikecualikan dari commit Git secara bawaan. Sebelum mengunggah dataset ke repositori publik, verifikasi lisensi dan izin distribusi ulang masing-masing dataset. Jika diizinkan, tambahkan berkas secara eksplisit ke Git dan tetap cantumkan atribusi sumber.
