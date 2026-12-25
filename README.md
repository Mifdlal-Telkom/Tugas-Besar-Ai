# Proyek Klasifikasi Gangguan Tidur Menggunakan KNN dan Algoritma Genetika

Proyek ini mengimplementasikan dua eksperimen klasifikasi Machine Learning menggunakan Python. Kedua dataset diproses dan dievaluasi **secara terpisah** karena memiliki struktur fitur, sumber data, dan label target yang berbeda.

1. **Dataset Onidra — klasifikasi insomnia:** memprediksi empat kategori pada kolom `Doctor Opinion Insomnia`, yaitu `No insomnia`, `Subthreshold insomnia`, `Moderate insomnia`, dan `Severe insomnia`.
2. **Dataset Kesehatan dan Gaya Hidup Tidur:** memprediksi tiga label pada kolom `Sleep Disorder`, yaitu `None`, `Insomnia`, dan `Sleep Apnea`. Dokumentasi publik menyebut dataset ini sintetis/fiktif, sehingga penggunaannya hanya untuk demonstrasi metode, bukan bukti kemampuan deteksi klinis Sleep Apnea.

Setiap eksperimen membandingkan dua model:

- **KNN Dasar:** nilai K dipilih menggunakan `GridSearchCV` pada data latih.
- **KNN + Algoritma Genetika (GA):** Algoritma Genetika memilih kombinasi fitur dan nilai K secara bersamaan.

> **Penting:** Onidra merupakan data survei terstruktur dengan anotasi klinisi, bukan rekaman polysomnography (PSG). Dataset Kesehatan dan Gaya Hidup Tidur yang disertakan dinyatakan sintetis/fiktif dalam dokumentasi publik. Aplikasi ini dibuat untuk pembelajaran dan penelitian akademik, bukan untuk diagnosis, skrining, atau rekomendasi medis.

## 1. Persyaratan perangkat lunak

- Python 3.10 atau lebih baru (disarankan Python 3.11 atau 3.12).
- `pip` untuk memasang pustaka Python.
- Windows, macOS, Linux, atau Google Colab.
- Memori komputer yang memadai untuk membaca berkas Excel Onidra.

## 2. Struktur folder proyek

```text
sleep-disorder-knn-ga/
├── data/
│   ├── templates/          # Templat CSV untuk data baru
│   ├── raw/                # Dataset sumber
│   ├── processed/          # Lokasi data hasil pemrosesan
│   └── README.md
├── notebooks/              # Notebook untuk setiap tahapan eksperimen
├── src/                    # Modul utama program
│   ├── config.py
│   ├── data.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── metrics.py
│   ├── ga.py
│   ├── eda.py
│   ├── experiment.py
│   └── inference.py
├── tests/                   # Pengujian otomatis
├── docs/                    # Panduan dan dokumentasi proyek
│   ├── LOCALHOST.md
│   ├── PANDUAN_KODE_KLASIFIKASI.md
│   ├── PANDUAN_MENJALANKAN.md
│   ├── DATASET_SUMMARY.md
│   └── ALUR_KERJA_DAN_JOBDESK.md
├── outputs/
│   ├── predictions/        # Lokasi hasil prediksi
│   ├── results/            # Tabel dan ringkasan hasil eksperimen
│   └── figures/            # Grafik dan matriks konfusi
├── models/                  # Model yang sudah dilatih
├── main.py                  # Program untuk menjalankan eksperimen
├── app.py                   # Aplikasi antarmuka Streamlit
├── setup_windows.bat        # Pemasangan pustaka pada Windows
├── run_app.bat              # Menjalankan aplikasi
├── run_training_quick.bat   # Menjalankan uji pelatihan singkat
├── requirements.txt         # Daftar pustaka Python
├── MODEL_CARD.md            # Ringkasan tujuan dan batasan model
└── README.md
```

## 3. Instalasi dan menjalankan proyek di Windows

### Langkah 1 — Ekstrak berkas ZIP

Ekstrak ZIP ke folder yang mudah ditemukan, misalnya:

```text
D:\Kuliah\Kecerdasan Buatan\sleep-disorder-knn-ga
```

Jangan menjalankan perintah langsung dari dalam berkas ZIP. Ekstrak seluruh isinya terlebih dahulu.

### Langkah 2 — Buka terminal pada folder proyek

Buka folder proyek melalui File Explorer. Klik bilah alamat, ketik `cmd`, lalu tekan Enter. Pastikan terminal berada pada folder yang berisi `main.py` dan `requirements.txt` dengan menjalankan:

```bat
dir
```

### Langkah 3 — Buat lingkungan Python terpisah

```bat
py -m venv .venv
```

### Langkah 4 — Aktifkan lingkungan Python

Jika menggunakan Command Prompt:

```bat
.venv\Scripts\activate.bat
```

Jika menggunakan PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Jika PowerShell menolak menjalankan skrip, gunakan Command Prompt atau jalankan Python melalui `.venv\Scripts\python.exe`.

### Langkah 5 — Pasang seluruh pustaka

Cara otomatis: klik dua kali `setup_windows.bat`.

Atau jalankan perintah berikut secara manual:

```bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Langkah 6 — Periksa dataset dan jalankan analisis eksplorasi

```bat
python main.py --dataset all --eda-only
```

Periksa ringkasan data pada `outputs/results/` dan grafik distribusi kelas pada `outputs/figures/`.

### Langkah 7 — Jalankan uji awal dengan konfigurasi ringan

```bat
python main.py --dataset all --population 4 --generations 2 --ga-cv 2
```

Perintah ini menggunakan populasi dan jumlah generasi kecil untuk memeriksa apakah alur program berjalan. **Hasil uji singkat ini tidak boleh digunakan sebagai hasil akhir penelitian.**

### Langkah 8 — Jalankan eksperimen

Untuk menjalankan kedua dataset dengan konfigurasi bawaan:

```bat
python main.py --dataset all
```

Eksperimen juga dapat dijalankan satu per satu:

```bat
python main.py --dataset insomnia
python main.py --dataset sleep_lifestyle
```

Pengaturan bawaan Algoritma Genetika pada kode adalah populasi 8 individu, 4 generasi, dan 3 lipatan validasi silang. Pengaturan ini merupakan konfigurasi awal program dan harus dijustifikasi atau diuji kembali sebelum dijadikan konfigurasi eksperimen akhir.

## 4. Menjalankan proyek di Google Colab

1. Unggah ZIP proyek ke Google Drive, lalu ekstrak.
2. Buka notebook baru di [Google Colab](https://colab.research.google.com/).
3. Hubungkan Google Drive:

```python
from google.colab import drive
drive.mount('/content/drive')
```

4. Pindah ke folder proyek (sesuaikan jalurnya dengan lokasi penyimpanan):

```python
%cd /content/drive/MyDrive/sleep-disorder-knn-ga
```

5. Pasang pustaka:

```python
!pip install -r requirements.txt
```

6. Jalankan analisis eksplorasi:

```python
!python main.py --dataset all --eda-only
```

7. Jalankan uji awal:

```python
!python main.py --dataset all --population 4 --generations 2 --ga-cv 2
```

8. Jika uji awal berhasil, jalankan konfigurasi eksperimen yang telah ditetapkan:

```python
!python main.py --dataset all
```

Notebook pada folder `notebooks/` juga dapat digunakan untuk mempelajari tahapan proyek secara terpisah. Pastikan jalur folder pada sel awal notebook sudah sesuai.

## 5. Menjalankan tahapan atau dataset tertentu

Hanya menjalankan analisis eksplorasi:

```bash
python main.py --dataset insomnia --eda-only
python main.py --dataset sleep_lifestyle --eda-only
```

Menjalankan eksperimen untuk satu dataset:

```bash
python main.py --dataset insomnia
python main.py --dataset sleep_lifestyle
```

Menjalankan kedua dataset:

```bash
python main.py --dataset all
```

Mengubah parameter Algoritma Genetika:

```bash
python main.py --dataset all --population 12 --generations 8 --ga-cv 3
```

Melihat seluruh pilihan perintah:

```bash
python main.py --help
```

## 6. Hasil yang dibuat program

Setelah eksperimen berhasil dijalankan, program membuat berkas berikut:

| Lokasi berkas | Isi |
|---|---|
| `outputs/results/model_comparison.csv` | Perbandingan KNN Dasar dan KNN + GA pada masing-masing dataset |
| `outputs/results/*_metrics.json` | Akurasi, presisi makro, recall makro, F1 makro, dan laporan klasifikasi |
| `outputs/results/*_predictions.csv` | Label sebenarnya dan label hasil prediksi pada data uji |
| `outputs/results/*_ga_history.csv` | Riwayat fitness pada setiap generasi GA |
| `outputs/results/*_summary.json` | Ringkasan eksperimen dan konfigurasi model |
| `outputs/figures/*_class_distribution.png` | Grafik distribusi kelas |
| `outputs/figures/*_confusion_matrix.png` | Matriks konfusi model |
| `outputs/figures/*_ga_convergence.png` | Grafik perkembangan fitness Algoritma Genetika |
| `models/*.joblib` | Model dan pipeline yang telah dilatih |
| `data/templates/*.csv` | Templat masukan untuk prediksi data baru |
| `outputs/predictions/` | Lokasi penyimpanan hasil prediksi |

## 7. Menjalankan aplikasi pada komputer sendiri (localhost)

Aplikasi menggunakan Streamlit dan memiliki empat menu: **Ringkasan, Pelatihan Model, Prediksi Manual, dan Prediksi CSV**.

Jalankan dari folder utama proyek:

```bash
python -m streamlit run app.py
```

Buka alamat berikut pada peramban:

```text
http://localhost:8501
```

Biarkan terminal tetap berjalan selama aplikasi digunakan. Untuk menghentikan server, tekan `Ctrl+C` pada terminal.

Panduan Windows yang lebih rinci tersedia pada [`docs/LOCALHOST.md`](docs/LOCALHOST.md). Untuk mengetahui letak kode yang menghasilkan kelas prediksi, baca [`docs/PANDUAN_KODE_KLASIFIKASI.md`](docs/PANDUAN_KODE_KLASIFIKASI.md).

### Fungsi menu aplikasi

1. **Ringkasan** — menampilkan perbandingan hasil KNN Dasar dan KNN + GA, metrik data uji, matriks konfusi, serta grafik perkembangan Algoritma Genetika.
2. **Pelatihan Model** — melatih model untuk kedua dataset dan menyimpan model serta hasil evaluasi.
3. **Prediksi Manual** — menerima masukan satu responden dan menampilkan kelas hasil prediksi.
4. **Prediksi CSV** — menyediakan templat, menerima beberapa baris data baru, menjalankan prediksi sekaligus, dan menyediakan berkas hasil untuk diunduh.

Model harus dilatih terlebih dahulu sebelum menu prediksi digunakan. Pelatihan dapat dilakukan melalui menu **Pelatihan Model** atau dengan perintah `python main.py --dataset all`.

### Format data baru

Templat tersedia pada `data/templates/` dan dapat diunduh kembali melalui menu Prediksi CSV. Setiap baris CSV mewakili satu data baru. Jangan sertakan kolom target atau label.

Untuk dataset Kesehatan dan Gaya Hidup Tidur, tekanan darah pada templat ditulis sebagai `Systolic_BP` dan `Diastolic_BP`. Aplikasi juga dapat menerima kolom `Blood Pressure` dengan format seperti `120/80`.

Prediksi menggunakan pipeline preprocessing yang telah dipelajari dari data latih. Model GA hanya menggunakan fitur yang terpilih saat pelatihan. Skor maksimum dari `predict_proba` adalah keluaran model, bukan probabilitas klinis yang telah dikalibrasi.

## 8. Menjalankan pengujian program

Jalankan dari folder utama proyek:

```bash
python -m unittest discover -s tests -v
```

Pengujian mencakup pemuatan kedua dataset, penanganan profil prediktor identik, pipeline preprocessing dan KNN, serta fungsi dasar Algoritma Genetika.

## 9. Metodologi dan pencegahan kebocoran data

- Kolom identitas peserta tidak digunakan sebagai fitur prediktor.
- Pada Onidra, target `Doctor Opinion Insomnia` memiliki empat kategori. Kolom `Doctor Opinion Anxiety`, butir ISI, HAM, dan AD dikeluarkan dari fitur untuk mengurangi risiko model mempelajari kembali instrumen atau indikator yang berkaitan dengan pembentukan label.
- Pada dataset Kesehatan dan Gaya Hidup Tidur, `Person ID` dikeluarkan. Kolom `Blood Pressure` dipisahkan menjadi fitur numerik `Systolic_BP` dan `Diastolic_BP`.
- Imputasi, encoding, dan scaling berada di dalam pipeline Scikit-learn. Parameter preprocessing dipelajari hanya dari bagian data latih pada setiap lipatan validasi.
- Nilai K untuk KNN Dasar dipilih menggunakan `GridSearchCV` pada data latih.
- Kromosom GA berisi gen biner untuk seleksi fitur dan satu gen indeks untuk nilai K. Nilai fitness menggunakan Macro-F1 dari validasi silang pada data latih.
- Data uji hanya digunakan untuk evaluasi akhir dan tidak digunakan dalam pencarian nilai K atau optimasi GA.
- Pada dataset Kesehatan dan Gaya Hidup Tidur, profil prediktor yang identik dikelompokkan saat pembagian data dan validasi silang. Audit menemukan 374 baris, 109 profil prediktor unik, serta 22 profil identik dengan label yang berbeda. Hal ini merupakan keterbatasan serius pada konsistensi label dataset.

Rincian sumber dan pemeriksaan data tersedia pada `data/README.md` dan `docs/DATASET_SUMMARY.md`.

## 10. Mengunggah proyek ke GitHub

Petunjuk tersedia pada `docs/UPLOAD_KE_GITHUB.md`. Berkas dataset mentah dan model hasil pelatihan dikecualikan dari commit secara bawaan melalui `.gitignore`. Sebelum mengunggah dataset ke repositori publik, periksa lisensi dan izin distribusi ulang dari masing-masing sumber.

## 11. Batasan interpretasi hasil

- Onidra merupakan survei terstruktur dengan label dari klinisi, bukan rekaman PSG atau diagnosis yang dihasilkan oleh aplikasi.
- Dataset Kesehatan dan Gaya Hidup Tidur yang disertakan disebut sintetis/fiktif dalam dokumentasi publik. Hasilnya hanya demonstrasi klasifikasi dan tidak membuktikan kemampuan mendeteksi Sleep Apnea secara klinis.
- Skor dari dua dataset tidak boleh dibandingkan untuk menyimpulkan bahwa satu gangguan lebih mudah diprediksi daripada gangguan lain karena sumber, fitur, komposisi kelas, dan proses pelabelannya berbeda.
- Model tidak boleh digunakan sebagai alat skrining, diagnosis, penentuan terapi, atau rekomendasi medis.

## 12. Sumber dataset

- Onidra, Mendeley Data, Versi 2: https://data.mendeley.com/datasets/sg2whyws4h/2 (DOI: `10.17632/sg2whyws4h.2`).
- Sleep Health and Lifestyle Dataset: https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset.
- Dokumentasi yang menyebut dataset Sleep Health sintetis: https://github.com/grascya/Sleep-Health_-Lifestyle-Dataset.
