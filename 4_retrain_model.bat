@echo off
call venv\Scripts\activate
python training\generate_corpus.py
python training\train_ner.py
python evaluation\evaluate.py
echo Restart the app (2_run_app.bat) to load the new model.
pause
