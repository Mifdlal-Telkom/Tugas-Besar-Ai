# Peta Kode: Dari Data Masukan hingga Hasil Klasifikasi

Dokumen ini menunjukkan lokasi kode yang menjalankan klasifikasi, khususnya untuk menjelaskan proses kepada dosen atau anggota kelompok.

## 1. Pemuatan dataset dan penentuan target

**Berkas:** `src/data.py`

Fungsi penting:
- `load_insomnia_dataset()` membaca berkas Onidra dan menetapkan target `Doctor Opinion Insomnia`.
- `load_sleep_lifestyle_dataset()` membaca dataset Kesehatan dan Gaya Hidup Tidur dan menetapkan target `Sleep Disorder`.
- `get_features_and_target()` memisahkan fitur prediktor (X) dari label target (y), sekaligus mengeluarkan kolom ID dan kandidat fitur yang berisiko menyebabkan kebocoran target.

Kedua dataset tidak digabung. Pemilihan dataset menentukan fungsi pemuat yang digunakan.

## 2. Persiapan fitur sebelum klasifikasi

**Berkas:** `src/preprocessing.py`

Fungsi `build_preprocessor()` membentuk transformasi berdasarkan jenis kolom:
- Kolom numerik: imputasi median, kemudian standardisasi dengan `StandardScaler`.
- Kolom kategorikal: imputasi modus, kemudian konversi kategori dengan `OneHotEncoder`.

**Berkas:** `src/models.py`

Fungsi `build_knn_pipeline()` menggabungkan preprocessing dan `KNeighborsClassifier` di dalam satu pipeline. Dengan susunan ini, preprocessing dipelajari hanya dari data yang diberikan kepada proses pelatihan pada setiap fold.

## 3. Bagian yang melatih model KNN

**Berkas:** `src/models.py` dan `src/experiment.py`

Pada `src/models.py`, fungsi `build_knn_pipeline()` membuat objek KNN melalui:

```python
KNeighborsClassifier(
    n_neighbors=int(k),
    weights=weights,
    metric="minkowski",
    p=2,
    n_jobs=1,
)
```

Pada model KNN Dasar, proses pencarian sekaligus pelatihan dilakukan melalui:

```python
search.fit(X_train, y_train, groups=groups_train)
best_baseline = search.best_estimator_
```

Pemanggilan tersebut berada di `src/experiment.py`. `GridSearchCV` menguji kandidat nilai K pada data latih dan menyimpan pipeline terbaik pada `best_baseline`. Pada model hasil optimasi GA, pipeline akhir dilatih melalui:

```python
ga_pipeline.fit(X_train_selected, y_train)
```

## 4. Bagian yang menjalankan Algoritma Genetika

**Berkas:** `src/ga.py`

Kelas `GeneticFeatureKOptimizer` mencari kombinasi fitur dan nilai K. Kromosom berisi gen biner untuk pemilihan fitur dan satu gen indeks untuk kandidat K.

Operator yang diterapkan:
1. Pembentukan populasi awal.
2. Evaluasi fitness dengan Macro-F1 dari validasi silang.
3. Seleksi turnamen.
4. Penyilangan (crossover).
5. Mutasi.
6. Elitisme.
7. Pengulangan hingga jumlah generasi yang ditentukan selesai.

Hasil optimasi mencakup daftar fitur terpilih, nilai K terbaik, nilai fitness, dan riwayat setiap generasi.

## 5. Bagian yang menghitung hasil klasifikasi untuk data baru

**Berkas:** `src/inference.py`

Fungsi `predict_records()` adalah bagian yang memproses satu atau beberapa data baru. Urutannya:
1. Memuat model tersimpan melalui `load_trained_model()`.
2. Memeriksa dan menyelaraskan kolom masukan melalui `normalize_prediction_frame()`.
3. Mengambil fitur yang dipilih GA jika model yang digunakan adalah KNN + GA.
4. Memanggil perintah klasifikasi:

```python
predictions = model.predict(model_input)
```

Nilai pada `predictions` merupakan label kelas yang dihasilkan model. Pada Onidra, labelnya termasuk `No insomnia`, `Subthreshold insomnia`, `Moderate insomnia`, atau `Severe insomnia`. Pada dataset Kesehatan dan Gaya Hidup Tidur, labelnya `None`, `Insomnia`, atau `Sleep Apnea`.

Jika model mendukung `predict_proba`, aplikasi juga mengambil skor keluaran kelas tertinggi. Skor tersebut bukan probabilitas klinis yang telah dikalibrasi dan bukan kepastian diagnosis.

## 6. Bagian yang menampilkan hasil pada aplikasi

**Berkas:** `app.py`

Fungsi `render_manual_prediction()`:
- Menampilkan formulir masukan satu data.
- Mengumpulkan nilai yang diisi pengguna.
- Memanggil `predict_records()`.
- Menampilkan label kelas melalui komponen `st.metric()`.

Fungsi `render_batch_prediction()`:
- Menerima berkas CSV.
- Memanggil `predict_records()` untuk seluruh baris.
- Menambahkan kolom hasil prediksi.
- Menampilkan tabel dan menyediakan berkas CSV untuk diunduh.

## 7. Bagian yang menghasilkan metrik evaluasi

**Berkas:** `src/metrics.py`

Fungsi `evaluate_and_save()` menghitung:
- Akurasi.
- Presisi makro.
- Recall makro.
- F1 makro.
- Laporan klasifikasi.
- Matriks konfusi.

Metrik ini dihitung dari hasil prediksi pada data uji, bukan dari data yang digunakan untuk optimasi.

## 8. Menjalankan eksperimen

Dari folder utama proyek:

```bash
python main.py --dataset insomnia
python main.py --dataset sleep_lifestyle
python main.py --dataset all
```

Perintah pertama menjalankan eksperimen Onidra, perintah kedua menjalankan dataset Kesehatan dan Gaya Hidup Tidur, sedangkan perintah ketiga menjalankan keduanya secara terpisah.

## 9. Menjalankan aplikasi

```bash
python -m streamlit run app.py
```

Buka `http://localhost:8501` pada peramban. Model harus dilatih terlebih dahulu agar menu prediksi dapat digunakan.

## 10. Ringkasan lokasi yang ditunjukkan saat presentasi

| Hal yang dijelaskan | Berkas dan fungsi |
|---|---|
| Membaca data Onidra | `src/data.py` → `load_insomnia_dataset()` |
| Menetapkan target dan fitur | `src/data.py` → `get_features_and_target()` |
| Preprocessing | `src/preprocessing.py` → `build_preprocessor()` |
| Membuat KNN | `src/models.py` → `build_knn_pipeline()` |
| Melatih KNN | `src/experiment.py` → proses `fit()` |
| Optimasi fitur dan K | `src/ga.py` → `GeneticFeatureKOptimizer.fit()` |
| Menghasilkan label prediksi | `src/inference.py` → `model.predict()` |
| Menampilkan hasil prediksi | `app.py` → `render_manual_prediction()` |
| Evaluasi model | `src/metrics.py` → `evaluate_and_save()` |
