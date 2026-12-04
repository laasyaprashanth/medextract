@echo off
echo ==========================================================
echo   MedExtract - Clinical NLP Platform : one-time setup
echo ==========================================================
python --version >nul 2>&1
if errorlevel 1 (
  echo Python is not installed or not in PATH.
  echo Install Python 3.10 - 3.13 from https://www.python.org and tick "Add Python to PATH".
  pause
  exit /b
)
echo [1/5] Creating virtual environment...
python -m venv venv
call venv\Scripts\activate
echo [2/5] Installing libraries (first time takes a few minutes)...
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-notebook.txt
echo [3/5] Generating training corpus and training the NER model...
python training\generate_corpus.py
python training\train_ner.py
echo [4/5] Evaluating on annotated clinical notes...
python evaluation\evaluate.py
echo [5/5] Running automated tests...
set LIVE_TERMINOLOGY=0
python -m pytest -q
echo.
echo Setup complete. Double-click 2_run_app.bat to start MedExtract.
pause
