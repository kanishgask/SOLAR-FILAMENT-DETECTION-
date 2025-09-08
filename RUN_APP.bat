@echo off
echo 🌞 Hybrid Solar Filament Detection - YOLOv11 + U-Net
echo =====================================================

echo.
echo 🔍 Checking Python...
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python not found! Please install Python first.
    pause
    exit /b 1
)

echo ✅ Python found!

echo.
echo 📦 Installing dependencies...
python -m pip install -r requirements.txt --quiet

echo.
echo 🚀 Starting Hybrid Solar Filament Detection App...
echo.
echo 💡 The app will open in your browser at: http://localhost:8501
echo 🛑 Press Ctrl+C to stop the app
echo.

python -m streamlit run hybrid_simple.py

pause

