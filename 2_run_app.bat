@echo off
call venv\Scripts\activate
echo Starting MedExtract... keep this window open (Ctrl+C to stop).
start "" http://127.0.0.1:8000
python app.py
pause
