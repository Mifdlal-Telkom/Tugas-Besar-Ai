# Templat Masukan untuk Prediksi

Berkas CSV di folder ini merupakan contoh susunan kolom untuk fitur **Prediksi CSV**. Templat terbaru juga dapat diunduh melalui aplikasi agar susunannya sesuai dengan skema dataset yang sedang digunakan.

- `template_input_insomnia.csv`: masukan fitur demografi dan kebiasaan untuk model Onidra.
- `template_input_sleep_lifestyle.csv`: masukan fitur gaya hidup dan kesehatan. Tekanan darah ditulis terpisah sebagai `Systolic_BP` dan `Diastolic_BP`.

Setiap baris mewakili satu responden atau satu data baru. Jangan tambahkan kolom target atau label. Kolom ID boleh disertakan, tetapi tidak digunakan sebagai fitur prediktor. Nilai pada templat hanyalah nilai awal untuk contoh dan harus diganti dengan data yang akan diprediksi.
