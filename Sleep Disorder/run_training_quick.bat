@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Lingkungan Python belum dibuat. Jalankan py -m venv .venv terlebih dahulu.
    pause
    exit /b 1
)
.venv\Scripts\python.exe main.py --dataset all --population 4 --generations 2 --ga-cv 2
pause
