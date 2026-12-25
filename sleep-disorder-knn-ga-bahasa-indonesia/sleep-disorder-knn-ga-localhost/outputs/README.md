# Berkas Hasil Eksperimen

Folder `results/` dan `figures/` akan terisi setelah proses analisis eksplorasi atau pelatihan model dijalankan.

Setelah menjalankan:

```bash
python main.py --dataset all --eda-only
```

program akan membuat:
- Ringkasan nama kolom dan jumlah nilai kosong.
- Distribusi label target.
- Grafik distribusi kelas.

Setelah menjalankan:

```bash
python main.py --dataset all
```

program akan menambahkan:
- Metrik evaluasi model KNN Dasar dan KNN + Algoritma Genetika.
- Laporan klasifikasi.
- Hasil prediksi pada data uji.
- Riwayat fitness Algoritma Genetika.
- Matriks konfusi.
- Grafik perkembangan nilai fitness setiap generasi.
- Tabel perbandingan model.

Nama berkas hasil mengikuti nama dataset dan model. Jangan menganggap hasil konfigurasi uji singkat sebagai hasil akhir penelitian.
