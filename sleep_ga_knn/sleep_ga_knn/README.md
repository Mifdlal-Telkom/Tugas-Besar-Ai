# Klasifikasi Gangguan Tidur dengan KNN + Seleksi Fitur Algoritma Genetika

Tugas Besar Kecerdasan Buatan — Universitas Telkom (2026/2027)

## Masalah
Mengklasifikasikan seseorang ke dalam 3 kelas: **None**, **Insomnia**, **Sleep Apnea**
dari data gaya hidup dan kesehatan. Algoritma Genetika (GA) memilih subset fitur terbaik
untuk K-Nearest Neighbors (KNN).

## Dataset
Sleep Health and Lifestyle Dataset (Kaggle) — `data/Sleep_health_and_lifestyle_dataset.csv`.
374 baris mentah, **242 duplikat dibuang -> 132 sampel unik** (73 None, 29 Insomnia, 30 Sleep Apnea).
Tanpa pembuangan duplikat, akurasi naik semu dari ~0.69 ke ~0.87 karena baris identik
masuk ke data latih dan uji sekaligus (lihat `leakage_check.py`).

## Struktur
| File | Isi |
|---|---|
| `src/preprocessing.py` | pembersihan, encoding, pemetaan fitur -> kolom |
| `src/genetic_algorithm.py` | GA dari nol: tournament, uniform crossover, bit-flip, elitisme |
| `src/experiment.py` | split 70/10/20, fitness GA, tuning K, evaluasi, pembanding |
| `main.py` | eksperimen utama + gambar |
| `repeated_experiment.py` | 30 pengulangan seed + uji statistik |
| `leakage_check.py` | bukti dampak duplikat |
| `outputs/` | tabel CSV dan gambar hasil |

## Cara menjalankan
```bash
pip install -r requirements.txt   # tambah: scipy
python main.py
python repeated_experiment.py run 0 10   # ulangi 10-20, 20-30
python repeated_experiment.py report
python leakage_check.py
```

## Rancangan GA
- Kromosom: 12 bit (1 bit per fitur asli; Occupation di-one-hot tetapi diatur 1 bit)
- Populasi 30, 30 generasi, crossover 0.8, mutasi 1/12, turnamen 3, elit 2
- Fitness = 0.95 x F1-macro (CV 5-fold x 2 ulangan, hanya data latih, K=5) + 0.05 x (1 - jumlah fitur terpilih / 12)
- MinMaxScaler berada di dalam pipeline sehingga tidak bocor antar-fold
- K akhir dituning (1..15) lewat CV untuk setiap set fitur agar perbandingan adil

## Hasil (30 pembagian data acak, set uji 20%)
| Metode | Fitur | Akurasi | F1-macro |
|---|---|---|---|
| KNN semua fitur | 12 | 0.688 ± 0.074 | 0.609 ± 0.109 |
| KNN + Filter MI | 3.2 | 0.689 ± 0.083 | 0.616 ± 0.101 |
| **KNN + GA** | 3.2 | **0.722 ± 0.063** | **0.648 ± 0.093** |

GA unggul rata-rata (F1 +0.039 vs semua fitur; lebih baik di 19/30 seed), namun selisih
**belum signifikan secara statistik** (paired t p = 0.085, Wilcoxon p = 0.105).
Fitur yang paling sering dipilih GA: Diastolic BP (60%), Systolic BP (57%), Physical Activity (43%).
