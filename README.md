# Klasifikasi Gangguan Tidur dengan KNN dan Algoritma Genetika

Tugas besar Kecerdasan Buatan. Ada dua percobaan yang dijalankan sendiri-sendiri, karena kolom, sumber data, dan labelnya beda:

1. **Onidra (insomnia).** Menebak kolom `Doctor Opinion Insomnia`: `No insomnia`, `Subthreshold insomnia`, `Moderate insomnia`, atau `Severe insomnia`.
2. **Kesehatan dan Gaya Hidup Tidur.** Menebak kolom `Sleep Disorder`: `None`, `Insomnia`, atau `Sleep Apnea`. Dataset ini sintetis, jadi hanya untuk mencoba metodenya.

Di tiap percobaan kami membandingkan:

- **KNN dasar**, nilai K dicari dengan `GridSearchCV`.
- **KNN + GA**, fitur dan nilai K dipilih sekaligus oleh Algoritma Genetika.

> Proyek ini untuk belajar, **bukan alat diagnosis**. Onidra adalah data survei dengan penilaian klinisi, bukan rekaman polysomnography (PSG).

## Yang dibutuhkan

- Python 3.10 ke atas (disarankan 3.11 atau 3.12) dan `pip`
- Windows, macOS, Linux, atau Google Colab
- RAM yang cukup untuk membuka file Excel Onidra

## Isi folder

Semua ada di dalam `Sleep Disorder/`.

```text
Sleep Disorder/
├── data/
│   ├── raw/            dataset asli
│   └── templates/      templat CSV untuk data baru
├── docs/               panduan tambahan
├── models/             model yang sudah dilatih
├── notebooks/          notebook per tahap
├── outputs/            hasil dan grafik
├── src/                kode utama
├── tests/              pengujian
├── app.py              aplikasi Streamlit
├── main.py             menjalankan eksperimen
├── requirements.txt
├── MODEL_CARD.md
└── *.bat               jalan pintas untuk Windows
```

## Menjalankan di Windows

Download atau clone repo ini, buka folder `Sleep Disorder`, lalu ketik `cmd` di address bar File Explorer.

Buat dan aktifkan virtual environment:

```bat
py -m venv .venv
.venv\Scripts\activate.bat
```

Kalau pakai PowerShell, aktifkan dengan `.\.venv\Scripts\Activate.ps1`. Kalau ditolak, pakai Command Prompt saja.

Pasang library (atau klik dua kali `setup_windows.bat`):

```bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Cek data dulu (hasilnya di `outputs/results/` dan `outputs/figures/`):

```bat
python main.py --dataset all --eda-only
```

Coba jalankan versi ringan untuk memastikan tidak ada error. Hasilnya jangan dipakai sebagai hasil akhir.

```bat
python main.py --dataset all --population 4 --generations 2 --ga-cv 2
```

Kalau aman, jalankan yang penuh:

```bat
python main.py --dataset all
```

## Menjalankan di Google Colab

Upload folder proyek ke Google Drive, lalu di notebook Colab:

```python
from google.colab import drive
drive.mount('/content/drive')

# sesuaikan dengan lokasi folder kamu
%cd "/content/drive/MyDrive/Tugas-Besar-Ai/Sleep Disorder"

!pip install -r requirements.txt
!python main.py --dataset all --eda-only
!python main.py --dataset all
```

Kalau pakai notebook di `notebooks/`, cek dulu path di sel paling atas.

## Pilihan perintah

```bash
python main.py --dataset insomnia            # Onidra saja
python main.py --dataset sleep_lifestyle     # dataset kedua saja
python main.py --dataset all --population 12 --generations 8 --ga-cv 3
python main.py --help
```

Tambahkan `--eda-only` kalau cuma mau analisis data.

Bawaan GA di kode: populasi 8, 4 generasi, 3-fold CV. Ini baru setelan awal, jadi perlu diuji lagi sebelum dipakai untuk eksperimen akhir.

## Aplikasi Streamlit

```bash
python -m streamlit run app.py
```

Buka `http://localhost:8501`. Untuk berhenti, tekan `Ctrl+C` di terminal.

Ada empat menu:

- **Ringkasan**: perbandingan hasil, confusion matrix, dan grafik GA
- **Pelatihan Model**: melatih dan menyimpan model
- **Prediksi Manual**: isi data satu responden
- **Prediksi CSV**: prediksi banyak data sekaligus, hasilnya bisa diunduh

Model harus sudah dilatih sebelum menu prediksi dipakai.

Untuk data baru, pakai templat di `data/templates/` (bisa juga diunduh dari menu Prediksi CSV). Satu baris untuk satu orang, tanpa kolom label. Di dataset kedua, tekanan darah ditulis sebagai `Systolic_BP` dan `Diastolic_BP`, atau `Blood Pressure` seperti `120/80`.

Angka dari `predict_proba` hanya keluaran model, bukan peluang klinis.

Panduan lain: [`docs/LOCALHOST.md`](<Sleep Disorder/docs/LOCALHOST.md>) dan [`docs/PANDUAN_KODE_KLASIFIKASI.md`](<Sleep Disorder/docs/PANDUAN_KODE_KLASIFIKASI.md>).

## File hasil

| File | Isi |
|---|---|
| `outputs/results/model_comparison.csv` | perbandingan kedua model |
| `outputs/results/*_metrics.json` | akurasi, presisi, recall, F1 makro, laporan klasifikasi |
| `outputs/results/*_predictions.csv` | label asli dan tebakan di data uji |
| `outputs/results/*_ga_history.csv` | fitness tiap generasi |
| `outputs/results/*_summary.json` | ringkasan dan konfigurasi |
| `outputs/figures/*.png` | grafik distribusi kelas dan perkembangan GA |
| `outputs/results/*_confusion_matrix.png` | confusion matrix |
| `models/*.joblib` | model tersimpan |

## Pengujian

```bash
python -m unittest discover -s tests -v
```

Yang diuji: pemuatan dataset, penanganan baris identik, pipeline KNN, dan fungsi dasar GA.

## Supaya tidak ada data bocor

- Kolom ID tidak dipakai sebagai fitur.
- Di Onidra, `Doctor Opinion Anxiety` serta butir ISI, HAM, dan AD dibuang karena berkaitan dengan pembentukan label.
- Di dataset kedua, `Blood Pressure` dipecah jadi sistolik dan diastolik.
- Imputasi, encoding, dan scaling ada di dalam pipeline, jadi hanya belajar dari data latih.
- Pencarian K dan GA hanya memakai data latih. Data uji dipakai di akhir saja.
- Di dataset kedua, baris dengan isi fitur yang sama dikelompokkan supaya tidak terpisah ke data latih dan uji.

Catatan penting soal dataset kedua: dari 374 baris hanya ada 109 profil unik, dan 22 profil yang sama persis punya label berbeda. Artinya labelnya tidak konsisten.

## Batasan

- Dataset kedua sintetis, jadi tidak membuktikan model bisa mendeteksi Sleep Apnea sungguhan.
- Skor kedua dataset tidak bisa dibandingkan langsung karena sumber, fitur, dan cara pelabelannya beda.
- Jangan dipakai untuk skrining, diagnosis, atau menentukan pengobatan.

## Sumber dataset

- [Onidra, Mendeley Data v2](https://data.mendeley.com/datasets/sg2whyws4h/2) (DOI: `10.17632/sg2whyws4h.2`)
- [Sleep Health and Lifestyle, Kaggle](https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset)
- [Keterangan bahwa dataset tersebut sintetis](https://github.com/grascya/Sleep-Health_-Lifestyle-Dataset)

Sebelum membagikan ulang dataset, cek dulu lisensinya.
