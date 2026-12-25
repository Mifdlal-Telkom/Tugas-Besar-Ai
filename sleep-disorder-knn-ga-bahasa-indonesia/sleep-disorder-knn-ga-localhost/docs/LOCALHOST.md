# Panduan Menjalankan Aplikasi pada Localhost (Windows)

Panduan ini menjelaskan cara menjalankan aplikasi Streamlit pada komputer sendiri. Aplikasi dapat dibuka melalui `http://localhost:8501` dan tidak perlu dipublikasikan ke internet.

## 1. Persiapan

Pastikan perangkat telah memiliki:
- Python versi 3.10 atau lebih baru (disarankan Python 3.11 atau 3.12).
- `pip` untuk memasang pustaka Python.
- Peramban seperti Chrome atau Edge.

Periksa instalasi Python melalui Command Prompt:

```bat
py --version
python --version
```

## 2. Ekstrak proyek

1. Unduh berkas ZIP proyek.
2. Klik kanan berkas ZIP, lalu pilih **Extract All** atau **Ekstrak Semua**.
3. Simpan folder hasil ekstraksi di lokasi yang mudah ditemukan, misalnya:

```text
D:\Kuliah\sleep-disorder-knn-ga
```

Jangan menjalankan perintah langsung dari dalam berkas ZIP. Ekstrak seluruh isi berkas terlebih dahulu.

## 3. Buka terminal pada folder proyek

1. Buka folder `sleep-disorder-knn-ga-localhost` melalui File Explorer.
2. Klik bilah alamat.
3. Ketik `cmd`, lalu tekan Enter.

Pastikan terminal berada di folder utama proyek. Perintah berikut harus menampilkan `main.py`, `app.py`, dan `requirements.txt`:

```bat
dir
```

## 4. Buat lingkungan Python terpisah

```bat
py -m venv .venv
```

Lingkungan ini memisahkan pustaka proyek dari instalasi Python lain pada komputer.

Aktifkan melalui **Command Prompt**:

```bat
.venv\Scripts\activate.bat
```

Atau melalui **PowerShell**:

```powershell
.\.venv\Scripts\Activate.ps1
```

Jika PowerShell menolak menjalankan skrip aktivasi, gunakan Command Prompt. Alternatifnya, jalankan Python langsung dari `.venv\Scripts\python.exe` tanpa aktivasi.

Setelah aktif, biasanya tulisan `(.venv)` muncul di awal baris terminal.

## 5. Pasang pustaka yang diperlukan

```bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Tunggu sampai proses pemasangan selesai tanpa pesan kegagalan.

## 6. Jalankan pelatihan model

Ada dua cara.

### Cara A — melalui aplikasi

1. Jalankan aplikasi pada langkah 7.
2. Pilih menu **Pelatihan Model**.
3. Tentukan ukuran populasi, jumlah generasi, dan jumlah lipatan validasi silang.
4. Klik **Latih kedua dataset**.

### Cara B — melalui terminal

Untuk menguji alur dengan konfigurasi ringan:

```bat
python main.py --dataset all --population 4 --generations 2 --ga-cv 2
```

Setelah perintah berhasil, model akan tersimpan pada folder `models/` dan hasil eksperimen tersimpan pada folder `outputs/`.

Konfigurasi ringan tersebut hanya untuk pemeriksaan awal, bukan hasil akhir penelitian.

Untuk menjalankan konfigurasi bawaan:

```bat
python main.py --dataset all
```

Pelatihan membutuhkan waktu dan sumber daya komputer. Kedua dataset juga dapat dilatih secara terpisah:

```bat
python main.py --dataset insomnia
python main.py --dataset sleep_lifestyle
```

## 7. Jalankan aplikasi pada localhost

Dari terminal yang sama dan masih berada pada folder utama proyek, jalankan:

```bat
python -m streamlit run app.py
```

Tunggu sampai terminal menampilkan alamat seperti:

```text
Local URL: http://localhost:8501
```

Buka peramban dan kunjungi:

```text
http://localhost:8501
```

Streamlit biasanya juga membuka peramban secara otomatis.

**Biarkan terminal tetap berjalan selama aplikasi digunakan.** Untuk menghentikan server, kembali ke terminal dan tekan `Ctrl+C`.

## 8. Menggunakan menu aplikasi

### A. Ringkasan

Menampilkan tabel perbandingan KNN Dasar dan KNN + Algoritma Genetika, metrik pada data uji, matriks konfusi, dan grafik perkembangan nilai fitness GA. Informasi akan tersedia setelah pelatihan berhasil dijalankan.

### B. Pelatihan Model

Melatih KNN Dasar dan KNN + Algoritma Genetika untuk dataset Onidra serta dataset Kesehatan dan Gaya Hidup Tidur. Model disimpan pada folder `models/`, sedangkan metrik dan grafik disimpan pada folder `outputs/`.

### C. Prediksi Manual

1. Buka menu **Prediksi Manual**.
2. Pilih dataset, yaitu **Insomnia — Dataset Onidra** atau **Kesehatan dan Gaya Hidup Tidur**.
3. Pilih model, yaitu **KNN Dasar** atau **KNN + Algoritma Genetika**.
4. Isi nilai fitur yang diminta pada formulir.
5. Klik **Jalankan prediksi**.
6. Hasil kelas prediksi akan ditampilkan.

Nilai awal pada formulir hanya contoh yang berasal dari ringkasan data latih. Ganti dengan nilai data baru yang ingin diuji.

### D. Prediksi CSV

1. Buka menu **Prediksi CSV**.
2. Pilih dataset dan model yang akan digunakan.
3. Klik **Unduh templat CSV**.
4. Isi satu baris untuk setiap data baru. Jangan sertakan kolom target atau label.
5. Unggah berkas CSV.
6. Periksa pratinjau data, kemudian klik **Prediksi semua baris**.
7. Periksa hasil klasifikasi dan unduh berkas hasilnya.

Untuk dataset Kesehatan dan Gaya Hidup Tidur, templat menggunakan kolom `Systolic_BP` dan `Diastolic_BP`. Aplikasi juga menerima kolom gabungan `Blood Pressure` dengan format seperti `120/80`.

## 9. Berkas hasil penting

Setelah pelatihan selesai, struktur berkas yang diharapkan adalah:

```text
models/
  insomnia_knn_baseline.joblib
  insomnia_knn_ga.joblib
  sleep_lifestyle_knn_baseline.joblib
  sleep_lifestyle_knn_ga.joblib

outputs/
  results/
  figures/
  predictions/
```

Berkas model harus tersedia sebelum menu prediksi dapat digunakan. Jika model belum ditemukan, jalankan pelatihan melalui aplikasi atau terminal.

## 10. Pemecahan masalah

### Perintah `py` atau `python` tidak dikenali

Pasang Python dari situs resmi Python dan aktifkan pilihan **Add Python to PATH** saat pemasangan. Setelah itu, tutup dan buka kembali Command Prompt.

### Muncul pesan `ModuleNotFoundError`

Pastikan lingkungan `.venv` telah aktif, lalu jalankan:

```bat
python -m pip install -r requirements.txt
```

### Perintah `streamlit` tidak dikenali

Gunakan bentuk berikut agar Streamlit dijalankan melalui Python pada lingkungan aktif:

```bat
python -m streamlit run app.py
```

### Port 8501 sedang digunakan

Jalankan aplikasi pada port lain:

```bat
python -m streamlit run app.py --server.port 8502
```

Kemudian buka `http://localhost:8502`.

### Model belum ditemukan

Buka menu **Pelatihan Model** atau jalankan:

```bat
python main.py --dataset all
```

### Kolom CSV tidak sesuai

Unduh templat dari menu **Prediksi CSV** dan gunakan nama kolom persis seperti pada templat. Kolom tambahan seperti ID boleh disertakan, tetapi tidak digunakan sebagai fitur.

### Ingin mengulang pelatihan dari awal

Cadangkan terlebih dahulu hasil yang masih diperlukan. Setelah itu, hapus berkas model lama pada `models/` dan hasil lama pada `outputs/results/` serta `outputs/figures/`, lalu jalankan pelatihan kembali.

## 11. Batasan penggunaan

- Onidra merupakan dataset survei terstruktur dengan anotasi klinisi. Hasil model bukan diagnosis medis.
- Dataset Kesehatan dan Gaya Hidup Tidur disebut sintetis/fiktif dalam dokumentasi publik. Hasilnya hanya untuk demonstrasi metode klasifikasi.
- Skor keluaran model bukan ukuran kepastian diagnosis.
- Aplikasi ini tidak boleh digunakan untuk skrining, diagnosis, penentuan terapi, atau keputusan medis lainnya.
