@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Pelatihan dan evaluasi model untuk kedua dataset
echo Menjalankan KNN Dasar dan KNN + Algoritma Genetika.
echo.
call .venv\Scripts\activate.bat
python main.py --dataset all
pause
