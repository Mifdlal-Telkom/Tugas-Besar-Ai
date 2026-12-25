@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Analisis eksplorasi data untuk kedua dataset
echo Memeriksa kolom, nilai kosong, dan distribusi kelas.
echo.
call .venv\Scripts\activate.bat
python main.py --dataset all --eda-only
pause
