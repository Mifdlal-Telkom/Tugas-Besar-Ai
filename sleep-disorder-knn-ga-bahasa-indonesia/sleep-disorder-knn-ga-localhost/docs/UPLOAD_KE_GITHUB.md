# Panduan Mengunggah Proyek ke GitHub

## 1. Persiapan

Pastikan proyek dapat dijalankan secara lokal. Dari folder utama proyek, jalankan:

```bash
python -m unittest discover -s tests -v
python main.py --dataset all --eda-only
```

Buat repositori kosong pada https://github.com/, misalnya dengan nama `sleep-disorder-knn-ga`.

## 2. Perhatikan berkas dataset

Berkas `.xlsx` dan `.csv` di dalam `data/raw/` dikecualikan dari commit secara bawaan melalui `.gitignore`. Dataset tetap disertakan dalam ZIP lokal, tetapi sebelum mengunggahnya ke repositori publik, periksa syarat lisensi dan izin distribusi ulang dari masing-masing sumber.

Jika izin distribusi ulang belum jelas atau tidak memperbolehkan, jangan unggah dataset mentah. Cantumkan tautan sumber pada `data/README.md`.

Berkas model `*.joblib`, lingkungan `.venv/`, cache, dan berkas `.env` juga dikecualikan dari commit.

## 3. Cara A — menggunakan GitHub Desktop

1. Pasang GitHub Desktop dari https://desktop.github.com/.
2. Buka GitHub Desktop dan masuk ke akun GitHub.
3. Pilih **File → Add Local Repository**, lalu tentukan folder proyek.
4. Jika folder belum menjadi repositori Git, pilih opsi untuk membuat repositori.
5. Periksa daftar perubahan. Pastikan dataset dan model yang tidak boleh dipublikasikan tidak ikut dipilih.
6. Isi ringkasan commit, misalnya `Menambahkan proyek klasifikasi tidur KNN dan GA`.
7. Klik **Commit to main**.
8. Klik **Publish repository** dan tentukan jenis akses sesuai instruksi dosen.
9. Buka repositori melalui peramban dan salin alamat URL-nya.

## 4. Cara B — menggunakan Git melalui terminal

Jalankan perintah berikut dari folder utama proyek. Ganti `USERNAME` dengan nama akun GitHub kelompok:

```bash
git init
git add .
git status
git commit -m "Proyek klasifikasi gangguan tidur dengan KNN dan GA"
git branch -M main
git remote add origin https://github.com/USERNAME/sleep-disorder-knn-ga.git
git push -u origin main
```

Periksa hasil `git status` sebelum melakukan commit. Jangan menambahkan dataset mentah ke GitHub sebelum izin distribusi ulang dipastikan.

## 5. Kolaborasi tiga anggota

- Buat branch untuk setiap anggota atau bagian pekerjaan.
- Simpan perubahan secara bertahap dan gunakan pesan commit yang menjelaskan perubahan.
- Buat Pull Request ke branch `main`, lalu minta anggota lain meninjau perubahan.
- Jangan mengubah preprocessing atau label tanpa mencatat alasannya.
- Pastikan seluruh anggota dapat memasang dependensi dan menjalankan ulang proyek berdasarkan README.
