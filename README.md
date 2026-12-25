# Klasifikasi Gangguan Tidur Menggunakan K-Nearest Neighbors dengan Optimasi Algoritma Genetika

Tugas Besar Kecerdasan Buatan, Program Studi Teknik Komputer, Fakultas Teknik Elektro, Universitas Telkom (2026).

Dosen pengampu: Dr. Budhi Irawan, S.Si., M.T.

## Anggota

| Nama | NIM |
|---|---|
| Mifdlal Zhafran Riyadi | 101032400038 |
| Jevon Alpha Alcander | 101032400005 |
| Emanuel Gelu Wae Raga | 101032400111 |

## Deskripsi

Sistem untuk mengklasifikasikan tingkat insomnia dan jenis gangguan tidur menggunakan K-Nearest Neighbors (KNN). Algoritma Genetika (GA) dipakai untuk memilih fitur dan nilai k. Proyek ini untuk pembelajaran, bukan alat diagnosis.

## Dataset

- [Onidra](https://data.mendeley.com/datasets/sg2whyws4h/2): 10.008 data, 17 fitur, label 4 tingkat insomnia.
- [Sleep Health and Lifestyle](https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset) (sintetis): 374 data, 12 fitur, label `None`, `Insomnia`, `Sleep Apnea`.

Dataset disimpan di `Sleep Disorder/data/raw/`.

## Alur

1. Pembagian data 80% latih dan 20% uji.
2. Imputasi, standardisasi, dan one-hot encoding (dipelajari dari data latih saja untuk mencegah data leakage).
3. KNN dasar: pencarian k dengan GridSearchCV.
4. KNN + GA: pemilihan fitur dan k.
5. Evaluasi pada data uji: akurasi, precision, recall, F1-score, confusion matrix.

## Struktur file

Semua ada di folder `Sleep Disorder/`.

- `main.py` : program utama (training dan evaluasi)
- `app.py` : aplikasi Streamlit
- `src/` : kode data, preprocessing, GA, evaluasi
- `data/` : dataset dan templat CSV
- `models/` : model yang sudah dilatih
- `outputs/` : hasil dan grafik
- `requirements.txt` : daftar pustaka

## Cara menjalankan

```bash
cd "Sleep Disorder"
pip install -r requirements.txt
python main.py
streamlit run app.py
```

## Hasil

| Dataset | Model | Akurasi | F1 makro |
|---|---|---|---|
| Onidra | KNN | 87,8% | 84,9% |
| Onidra | KNN + GA | 87,1% | 85,3% |
| Sleep Health | KNN | 86,7% | 83,4% |
| Sleep Health | KNN + GA | 89,3% | 87,5% |

## Tautan

- Laporan: (isi link Drive)
- Video presentasi: (isi link YouTube)
