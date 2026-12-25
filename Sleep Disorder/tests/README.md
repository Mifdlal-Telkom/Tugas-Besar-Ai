# Panduan Pengujian Program

Jalankan perintah berikut dari folder utama proyek:

```bash
python -m unittest discover -s tests -v
```

Pengujian otomatis mencakup:
- Pemuatan dataset Onidra dan Kesehatan dan Gaya Hidup Tidur.
- Pemeriksaan kategori target.
- Pembuatan templat masukan dan validasi kolom prediksi.
- Penerimaan tekanan darah gabungan pada dataset Kesehatan dan Gaya Hidup Tidur.
- Pipeline preprocessing dan KNN.
- Representasi kromosom serta proses dasar Algoritma Genetika.

Pengujian menggunakan data kecil khusus pengujian untuk memeriksa fungsi program. Hasil pengujian ini bukan hasil evaluasi penelitian.
