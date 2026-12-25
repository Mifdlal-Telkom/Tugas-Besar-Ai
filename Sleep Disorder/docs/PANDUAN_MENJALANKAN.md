# Panduan Menjalankan Proyek

Untuk menjalankan aplikasi melalui localhost pada Windows, ikuti panduan lengkap di [`LOCALHOST.md`](LOCALHOST.md).

Ringkasan perintah dari folder utama proyek:

```bat
py -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python main.py --dataset all --population 4 --generations 2 --ga-cv 2
python -m streamlit run app.py
```

Setelah server berjalan, buka `http://localhost:8501`.

Cara yang lebih praktis:
1. Klik dua kali `setup_windows.bat` untuk membuat lingkungan Python dan memasang pustaka.
2. Setelah pemasangan selesai, klik dua kali `run_app.bat` untuk membuka aplikasi.
3. Untuk menghentikan aplikasi, kembali ke jendela terminal lalu tekan `Ctrl+C`.

**Catatan:** perintah dengan populasi 4 dan 2 generasi di atas hanya untuk uji alur. Jangan gunakan hasilnya sebagai hasil akhir penelitian.
