@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ==========================================
echo Persiapan Proyek Klasifikasi Tidur KNN + GA (Windows)
echo ==========================================
where py >nul 2>nul
if errorlevel 1 (
    echo Python Launcher (py) tidak ditemukan.
    echo Instal Python 3.10+ dan centang Tambahkan Python ke PATH.
    pause
    exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
    echo Membuat lingkungan Python...
    py -m venv .venv
    if errorlevel 1 goto error
)
echo Memperbarui pip...
.venv\Scripts\python.exe -m pip install --upgrade pip
if errorlevel 1 goto error
echo Memasang pustaka yang diperlukan...
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto error
echo.
echo Persiapan selesai. Jalankan run_app.bat untuk membuka aplikasi pada localhost.
pause
exit /b 0
:error
echo.
echo Persiapan gagal. Periksa pesan kesalahan di atas dan koneksi internet.
pause
exit /b 1
