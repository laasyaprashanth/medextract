@echo off
call venv\Scripts\activate
set LIVE_TERMINOLOGY=0
python -m pytest -v
pause
