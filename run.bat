@echo off
echo.
echo   Handwriting Feedback App
echo   ========================
echo.
echo   Installing dependencies...
pip install -r "%~dp0requirements.txt"
echo.
echo   Starting server at http://localhost:5000
echo   Press Ctrl+C to stop.
echo.
python "%~dp0src\app.py"
pause
