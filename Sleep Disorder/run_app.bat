@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Lingkungan Python belum tersedia.
    echo Jalankan setup_windows.bat terlebih dahulu.
    pause
    exit /b 1
)
.venv\Scripts\python.exe -m streamlit run app.py
pause
