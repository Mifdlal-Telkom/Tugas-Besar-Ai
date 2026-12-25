# Catatan Perbaikan Kesalahan Masukan Prediksi Manual

## Gejala
Streamlit menampilkan `StreamlitMixedNumericTypeError` pada halaman Prediksi Manual saat dataset Kesehatan dan Gaya Hidup Tidur dipilih.

## Penyebab
Untuk fitur numerik bertipe bilangan bulat, skema masukan sebelumnya mengirim `step=1.0` (tipe `float`), sementara `min_value`, `max_value`, dan `value` bertipe `int`. Streamlit mensyaratkan seluruh argumen numerik pada `st.number_input` menggunakan tipe data yang konsisten.

## Perbaikan
- Pada `src/inference.py`, nilai `step` sekarang bertipe `int` untuk fitur bilangan bulat dan `float` untuk fitur desimal.
- Pada `app.py`, nilai `min_value`, `max_value`, `value`, dan `step` dikonversi secara konsisten berdasarkan tipe fitur.
- Format tampilan bilangan bulat dan desimal dibedakan.

## Pemeriksaan setelah perbaikan
- Tujuh pengujian otomatis berhasil dijalankan.
- Skema masukan dataset Kesehatan dan Gaya Hidup Tidur diperiksa. `Age`, `Quality of Sleep`, `Physical Activity Level`, `Stress Level`, `Heart Rate`, `Daily Steps`, `Systolic_BP`, dan `Diastolic_BP` menggunakan tipe bilangan bulat secara konsisten.
- `Sleep Duration` menggunakan tipe desimal secara konsisten.
- Seluruh 15 berkas Python pada paket yang diuji lolos pemeriksaan sintaks.

Pemeriksaan tersebut mencakup pengujian otomatis dan struktur skema. Tampilan Streamlit tetap perlu diuji pada komputer pengguna.

## Menjalankan kembali aplikasi

```bash
python -m streamlit run app.py
```
